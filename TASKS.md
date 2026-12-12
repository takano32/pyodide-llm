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
- [ ] T1860 [低][WGSL][検証] `src/runtime/shaders/wgsl/gated_residual.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1860.1 [低][WebGPU] `src/runtime/shaders/wgsl/gated_residual.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1860.1.1 [低][WGSL] `src/runtime/shaders/wgsl/gated_residual.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1860.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/gated_residual.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1860.2 [低][WGSL] `src/runtime/shaders/wgsl/gated_residual.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1860.2.1 [低][WGSL] `src/runtime/shaders/wgsl/gated_residual.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1860.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/gated_residual.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1860.3 [低][検証] `src/runtime/shaders/wgsl/gated_residual.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1860.3.1 [低][テスト] `src/runtime/shaders/wgsl/gated_residual.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1860.3.2 [低][CI] `src/runtime/shaders/wgsl/gated_residual.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1861 [低][WGSL][検証] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1861.1 [低][WebGPU] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1861.1.1 [低][WGSL] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1861.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1861.2 [低][WGSL] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1861.2.1 [低][WGSL] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1861.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1861.3 [低][検証] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1861.3.1 [低][テスト] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1861.3.2 [低][CI] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1862 [低][WGSL][検証] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1862.1 [低][WebGPU] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1862.1.1 [低][WGSL] `src/runtime/shaders/wgsl/llama4_attn.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1862.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1862.2 [低][WGSL] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1862.2.1 [低][WGSL] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1862.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1862.3 [低][検証] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1862.3.1 [低][テスト] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1862.3.2 [低][CI] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1863 [低][WGSL][検証] `src/runtime/shaders/wgsl/mla_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1863.1 [低][WebGPU] `src/runtime/shaders/wgsl/mla_attn.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1863.1.1 [低][WGSL] `src/runtime/shaders/wgsl/mla_attn.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1863.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/mla_attn.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1863.2 [低][WGSL] `src/runtime/shaders/wgsl/mla_attn.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1863.2.1 [低][WGSL] `src/runtime/shaders/wgsl/mla_attn.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1863.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/mla_attn.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1863.3 [低][検証] `src/runtime/shaders/wgsl/mla_attn.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1863.3.1 [低][テスト] `src/runtime/shaders/wgsl/mla_attn.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1863.3.2 [低][CI] `src/runtime/shaders/wgsl/mla_attn.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1864 [低][WGSL][検証] `src/runtime/shaders/wgsl/moe.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1864.1 [低][WebGPU] `src/runtime/shaders/wgsl/moe.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1864.1.1 [低][WGSL] `src/runtime/shaders/wgsl/moe.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1864.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/moe.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1864.2 [低][WGSL] `src/runtime/shaders/wgsl/moe.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1864.2.1 [低][WGSL] `src/runtime/shaders/wgsl/moe.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1864.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/moe.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1864.3 [低][検証] `src/runtime/shaders/wgsl/moe.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1864.3.1 [低][テスト] `src/runtime/shaders/wgsl/moe.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1864.3.2 [低][CI] `src/runtime/shaders/wgsl/moe.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1865 [低][WGSL][検証] `src/runtime/shaders/wgsl/mxfp4.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1865.1 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1865.1.1 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1865.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1865.2 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1865.2.1 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1865.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1865.3 [低][検証] `src/runtime/shaders/wgsl/mxfp4.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1865.3.1 [低][テスト] `src/runtime/shaders/wgsl/mxfp4.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1865.3.2 [低][CI] `src/runtime/shaders/wgsl/mxfp4.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1866 [低][WGSL][検証] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1866.1 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1866.1.1 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1866.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1866.2 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1866.2.1 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1866.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1866.3 [低][検証] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1866.3.1 [低][テスト] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1866.3.2 [低][CI] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1867 [低][WGSL][検証] `src/runtime/shaders/wgsl/quantize.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1867.1 [低][WebGPU] `src/runtime/shaders/wgsl/quantize.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1867.1.1 [低][WGSL] `src/runtime/shaders/wgsl/quantize.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1867.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/quantize.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1867.2 [低][WGSL] `src/runtime/shaders/wgsl/quantize.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1867.2.1 [低][WGSL] `src/runtime/shaders/wgsl/quantize.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1867.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/quantize.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1867.3 [低][検証] `src/runtime/shaders/wgsl/quantize.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1867.3.1 [低][テスト] `src/runtime/shaders/wgsl/quantize.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1867.3.2 [低][CI] `src/runtime/shaders/wgsl/quantize.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1868 [低][WGSL][検証] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1868.1 [低][WebGPU] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1868.1.1 [低][WGSL] `src/runtime/shaders/wgsl/rmsnorm.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1868.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1868.2 [低][WGSL] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1868.2.1 [低][WGSL] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1868.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1868.3 [低][検証] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1868.3.1 [低][テスト] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1868.3.2 [低][CI] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1869 [低][WGSL][検証] `src/runtime/shaders/wgsl/rope.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1869.1 [低][WebGPU] `src/runtime/shaders/wgsl/rope.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1869.1.1 [低][WGSL] `src/runtime/shaders/wgsl/rope.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1869.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/rope.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1869.2 [低][WGSL] `src/runtime/shaders/wgsl/rope.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1869.2.1 [低][WGSL] `src/runtime/shaders/wgsl/rope.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1869.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/rope.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1869.3 [低][検証] `src/runtime/shaders/wgsl/rope.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1869.3.1 [低][テスト] `src/runtime/shaders/wgsl/rope.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1869.3.2 [低][CI] `src/runtime/shaders/wgsl/rope.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1870 [低][WGSL][検証] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1870.1 [低][WebGPU] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1870.1.1 [低][WGSL] `src/runtime/shaders/wgsl/sparse_attn.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1870.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1870.2 [低][WGSL] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1870.2.1 [低][WGSL] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1870.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1870.3 [低][検証] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1870.3.1 [低][テスト] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1870.3.2 [低][CI] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1871 [低][WGSL][検証] `src/runtime/shaders/wgsl/subgroup.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1871.1 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1871.1.1 [低][WGSL] `src/runtime/shaders/wgsl/subgroup.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1871.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1871.2 [低][WGSL] `src/runtime/shaders/wgsl/subgroup.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1871.2.1 [低][WGSL] `src/runtime/shaders/wgsl/subgroup.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1871.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1871.3 [低][検証] `src/runtime/shaders/wgsl/subgroup.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1871.3.1 [低][テスト] `src/runtime/shaders/wgsl/subgroup.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1871.3.2 [低][CI] `src/runtime/shaders/wgsl/subgroup.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1872 [低][WGSL][検証] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1872.1 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1872.1.1 [低][WGSL] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1872.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1872.2 [低][WGSL] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1872.2.1 [低][WGSL] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1872.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1872.3 [低][検証] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1872.3.1 [低][テスト] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1872.3.2 [低][CI] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1873 [低][WGSL][検証] `src/runtime/shaders/wgsl/vit_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1873.1 [低][WebGPU] `src/runtime/shaders/wgsl/vit_attn.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1873.1.1 [低][WGSL] `src/runtime/shaders/wgsl/vit_attn.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1873.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/vit_attn.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1873.2 [低][WGSL] `src/runtime/shaders/wgsl/vit_attn.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1873.2.1 [低][WGSL] `src/runtime/shaders/wgsl/vit_attn.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1873.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/vit_attn.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1873.3 [低][検証] `src/runtime/shaders/wgsl/vit_attn.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1873.3.1 [低][テスト] `src/runtime/shaders/wgsl/vit_attn.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1873.3.2 [低][CI] `src/runtime/shaders/wgsl/vit_attn.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1874 [低][WGSL][検証] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1874.1 [低][WebGPU] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1874.1.1 [低][WGSL] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1874.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1874.2 [低][WGSL] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1874.2.1 [低][WGSL] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1874.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1874.3 [低][検証] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1874.3.1 [低][テスト] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1874.3.2 [低][CI] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1875 [低][WebGPU][検証] `src/runtime/shaders/wgsl-bundle.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
  - [ ] T1875.1 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1875.1.1 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1875.1.2 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1875.2 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1875.2.1 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1875.2.2 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1875.3 [低][検証] `src/runtime/shaders/wgsl-bundle.ts` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1875.3.1 [低][テスト] `src/runtime/shaders/wgsl-bundle.ts` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1875.3.2 [低][CI] `src/runtime/shaders/wgsl-bundle.ts` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1894 [低][WebGPU][WGSL] WGSL コード生成時のインデント・行番号コメント付与による `naga`/Dawn エラー行特定の迅速化 — 未着手
  - [ ] T1894.1 [低][WebGPU] `naga` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1894.1.1 [低][WGSL] `naga` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1894.1.2 [低][WebGPU] `naga` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1894.2 [低][WGSL] `naga` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1894.2.1 [低][WGSL] `naga` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1894.2.2 [低][WebGPU] `naga` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1894.3 [低][検証] `naga` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1894.3.1 [低][テスト] `naga` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1894.3.2 [低][CI] `naga` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘルパ関数・未使用バインディング宣言を自動検出する静的チェック追加 — 未着手
  - [ ] T1895.1 [低][WebGPU] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1895.1.1 [低][WGSL] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1895.1.2 [低][WebGPU] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1895.2 [低][WGSL] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1895.2.1 [低][WGSL] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1895.2.2 [低][WebGPU] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1895.3 [低][検証] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1895.3.1 [低][テスト] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1895.3.2 [低][CI] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1896 [低][WebGPU][性能] GPU 側トークンサンプリング（argmax / top-k）有効時の 4B 読み戻し vs 全語彙 logits 読み戻しの速度差定量化 — 未着手
  - [ ] T1896.1 [低][WebGPU] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1896.1.1 [低][WGSL] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1896.1.2 [低][WebGPU] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1896.2 [低][WGSL] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1896.2.1 [低][WGSL] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1896.2.2 [低][WebGPU] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1896.3 [低][検証] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1896.3.1 [低][テスト] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1896.3.2 [低][CI] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェーダ全種（int8 / int6 / Q4_K / Q6_K / ternary / binary / MXFP4）の単体数値一致表自動生成 — 未着手
  - [ ] T1897.1 [低][WebGPU] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1897.1.1 [低][WGSL] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1897.1.2 [低][WebGPU] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1897.2 [低][WGSL] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1897.2.1 [低][WGSL] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1897.2.2 [低][WebGPU] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1897.3 [低][検証] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1897.3.1 [低][テスト] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1897.3.2 [低][CI] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1899 [低][WebGPU][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の差分サイズ監視とビルド時自動チェックの高速化 — 未着手
  - [ ] T1899.1 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1899.1.1 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1899.1.2 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1899.2 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1899.2.1 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1899.2.2 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1899.3 [低][検証] `src/runtime/shaders/wgsl-bundle.ts` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1899.3.1 [低][テスト] `src/runtime/shaders/wgsl-bundle.ts` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1899.3.2 [低][CI] `src/runtime/shaders/wgsl-bundle.ts` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1900 [低][WebGPU][ドキュメント] `docs/notes/adding/shaders.md` に `naga` 検証・`GPUPipelineLayout` 共有・ストレージポインタ禁止規約を追記 — 未着手
  - [ ] T1900.1 [低][WebGPU] `docs/notes/adding/shaders.md` の仕様・バインドレイアウト・境界条件棚卸し — 未着手
    - [ ] T1900.1.1 [低][WGSL] `docs/notes/adding/shaders.md` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 未着手
    - [ ] T1900.1.2 [低][WebGPU] `docs/notes/adding/shaders.md` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 未着手
  - [ ] T1900.2 [低][WGSL] `docs/notes/adding/shaders.md` の実装改修・シェーダ最適化と CPU フォールバック整合 — 未着手
    - [ ] T1900.2.1 [低][WGSL] `docs/notes/adding/shaders.md` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 未着手
    - [ ] T1900.2.2 [低][WebGPU] `docs/notes/adding/shaders.md` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 未着手
  - [ ] T1900.3 [低][検証] `docs/notes/adding/shaders.md` の `naga`・Dawn・数値一致回帰テスト固定 — 未着手
    - [ ] T1900.3.1 [低][テスト] `docs/notes/adding/shaders.md` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 未着手
    - [ ] T1900.3.2 [低][CI] `docs/notes/adding/shaders.md` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 未着手
- [ ] T1901 [低][WASM][カーネル] `kernels/binary.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1901.1 [低][WASM] `kernels/binary.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1901.1.1 [低][WASM] `kernels/binary.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1901.1.2 [低][性能] `kernels/binary.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1901.2 [低][WASM] `kernels/binary.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1901.2.1 [低][WASM] `kernels/binary.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1901.2.2 [低][性能] `kernels/binary.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1901.3 [低][検証] `kernels/binary.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1901.3.1 [低][テスト] `kernels/binary.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1901.3.2 [低][ベンチマーク] `kernels/binary.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1902 [低][WASM][カーネル] `kernels/blocks/mxfp4.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1902.1 [低][WASM] `kernels/blocks/mxfp4.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1902.1.1 [低][WASM] `kernels/blocks/mxfp4.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1902.1.2 [低][性能] `kernels/blocks/mxfp4.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1902.2 [低][WASM] `kernels/blocks/mxfp4.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1902.2.1 [低][WASM] `kernels/blocks/mxfp4.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1902.2.2 [低][性能] `kernels/blocks/mxfp4.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1902.3 [低][検証] `kernels/blocks/mxfp4.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1902.3.1 [低][テスト] `kernels/blocks/mxfp4.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1902.3.2 [低][ベンチマーク] `kernels/blocks/mxfp4.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1903 [低][WASM][カーネル] `kernels/blocks/row.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1903.1 [低][WASM] `kernels/blocks/row.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1903.1.1 [低][WASM] `kernels/blocks/row.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1903.1.2 [低][性能] `kernels/blocks/row.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1903.2 [低][WASM] `kernels/blocks/row.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1903.2.1 [低][WASM] `kernels/blocks/row.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1903.2.2 [低][性能] `kernels/blocks/row.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1903.3 [低][検証] `kernels/blocks/row.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1903.3.1 [低][テスト] `kernels/blocks/row.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1903.3.2 [低][ベンチマーク] `kernels/blocks/row.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1905 [低][WASM][カーネル] `kernels/blocks/token.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1905.1 [低][WASM] `kernels/blocks/token.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1905.1.1 [低][WASM] `kernels/blocks/token.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1905.1.2 [低][性能] `kernels/blocks/token.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1905.2 [低][WASM] `kernels/blocks/token.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1905.2.1 [低][WASM] `kernels/blocks/token.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1905.2.2 [低][性能] `kernels/blocks/token.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1905.3 [低][検証] `kernels/blocks/token.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1905.3.1 [低][テスト] `kernels/blocks/token.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1905.3.2 [低][ベンチマーク] `kernels/blocks/token.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1906 [低][WASM][カーネル] `kernels/blocks/token_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1906.1 [低][WASM] `kernels/blocks/token_relaxed.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1906.1.1 [低][WASM] `kernels/blocks/token_relaxed.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1906.1.2 [低][性能] `kernels/blocks/token_relaxed.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1906.2 [低][WASM] `kernels/blocks/token_relaxed.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1906.2.1 [低][WASM] `kernels/blocks/token_relaxed.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1906.2.2 [低][性能] `kernels/blocks/token_relaxed.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1906.3 [低][検証] `kernels/blocks/token_relaxed.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1906.3.1 [低][テスト] `kernels/blocks/token_relaxed.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1906.3.2 [低][ベンチマーク] `kernels/blocks/token_relaxed.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1908 [低][WASM][カーネル] `kernels/blocks.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1908.1 [低][WASM] `kernels/blocks.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1908.1.1 [低][WASM] `kernels/blocks.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1908.1.2 [低][性能] `kernels/blocks.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1908.2 [低][WASM] `kernels/blocks.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1908.2.1 [低][WASM] `kernels/blocks.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1908.2.2 [低][性能] `kernels/blocks.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1908.3 [低][検証] `kernels/blocks.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1908.3.1 [低][テスト] `kernels/blocks.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1908.3.2 [低][ベンチマーク] `kernels/blocks.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1909 [低][WASM][カーネル] `kernels/blocks_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1909.1 [低][WASM] `kernels/blocks_relaxed.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1909.1.1 [低][WASM] `kernels/blocks_relaxed.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1909.1.2 [低][性能] `kernels/blocks_relaxed.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1909.2 [低][WASM] `kernels/blocks_relaxed.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1909.2.1 [低][WASM] `kernels/blocks_relaxed.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1909.2.2 [低][性能] `kernels/blocks_relaxed.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1909.3 [低][検証] `kernels/blocks_relaxed.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1909.3.1 [低][テスト] `kernels/blocks_relaxed.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1909.3.2 [低][ベンチマーク] `kernels/blocks_relaxed.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1911 [低][WASM][カーネル] `kernels/ceilings.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1911.1 [低][WASM] `kernels/ceilings.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1911.1.1 [低][WASM] `kernels/ceilings.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1911.1.2 [低][性能] `kernels/ceilings.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1911.2 [低][WASM] `kernels/ceilings.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1911.2.1 [低][WASM] `kernels/ceilings.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1911.2.2 [低][性能] `kernels/ceilings.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1911.3 [低][検証] `kernels/ceilings.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1911.3.1 [低][テスト] `kernels/ceilings.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1911.3.2 [低][ベンチマーク] `kernels/ceilings.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1912 [低][WASM][カーネル] `kernels/ceilings_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1912.1 [低][WASM] `kernels/ceilings_relaxed.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1912.1.1 [低][WASM] `kernels/ceilings_relaxed.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1912.1.2 [低][性能] `kernels/ceilings_relaxed.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1912.2 [低][WASM] `kernels/ceilings_relaxed.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1912.2.1 [低][WASM] `kernels/ceilings_relaxed.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1912.2.2 [低][性能] `kernels/ceilings_relaxed.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1912.3 [低][検証] `kernels/ceilings_relaxed.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1912.3.1 [低][テスト] `kernels/ceilings_relaxed.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1912.3.2 [低][ベンチマーク] `kernels/ceilings_relaxed.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1915 [低][WASM][カーネル] `kernels/kernel/halves.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1915.1 [低][WASM] `kernels/kernel/halves.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1915.1.1 [低][WASM] `kernels/kernel/halves.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1915.1.2 [低][性能] `kernels/kernel/halves.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1915.2 [低][WASM] `kernels/kernel/halves.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1915.2.1 [低][WASM] `kernels/kernel/halves.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1915.2.2 [低][性能] `kernels/kernel/halves.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1915.3 [低][検証] `kernels/kernel/halves.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1915.3.1 [低][テスト] `kernels/kernel/halves.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1915.3.2 [低][ベンチマーク] `kernels/kernel/halves.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1916 [低][WASM][カーネル] `kernels/kernel/math.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1916.1 [低][WASM] `kernels/kernel/math.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1916.1.1 [低][WASM] `kernels/kernel/math.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1916.1.2 [低][性能] `kernels/kernel/math.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1916.2 [低][WASM] `kernels/kernel/math.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1916.2.1 [低][WASM] `kernels/kernel/math.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1916.2.2 [低][性能] `kernels/kernel/math.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1916.3 [低][検証] `kernels/kernel/math.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1916.3.1 [低][テスト] `kernels/kernel/math.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1916.3.2 [低][ベンチマーク] `kernels/kernel/math.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1918 [低][WASM][カーネル] `kernels/kernel/nextgen.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1918.1 [低][WASM] `kernels/kernel/nextgen.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1918.1.1 [低][WASM] `kernels/kernel/nextgen.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1918.1.2 [低][性能] `kernels/kernel/nextgen.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1918.2 [低][WASM] `kernels/kernel/nextgen.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1918.2.1 [低][WASM] `kernels/kernel/nextgen.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1918.2.2 [低][性能] `kernels/kernel/nextgen.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1918.3 [低][検証] `kernels/kernel/nextgen.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1918.3.1 [低][テスト] `kernels/kernel/nextgen.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1918.3.2 [低][ベンチマーク] `kernels/kernel/nextgen.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1924 [低][WASM][カーネル] `kernels/relaxed/dots.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1924.1 [低][WASM] `kernels/relaxed/dots.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1924.1.1 [低][WASM] `kernels/relaxed/dots.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1924.1.2 [低][性能] `kernels/relaxed/dots.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1924.2 [低][WASM] `kernels/relaxed/dots.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1924.2.1 [低][WASM] `kernels/relaxed/dots.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1924.2.2 [低][性能] `kernels/relaxed/dots.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1924.3 [低][検証] `kernels/relaxed/dots.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1924.3.1 [低][テスト] `kernels/relaxed/dots.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1924.3.2 [低][ベンチマーク] `kernels/relaxed/dots.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1925 [低][WASM][カーネル] `kernels/relaxed/int8.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1925.1 [低][WASM] `kernels/relaxed/int8.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1925.1.1 [低][WASM] `kernels/relaxed/int8.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1925.1.2 [低][性能] `kernels/relaxed/int8.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1925.2 [低][WASM] `kernels/relaxed/int8.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1925.2.1 [低][WASM] `kernels/relaxed/int8.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1925.2.2 [低][性能] `kernels/relaxed/int8.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1925.3 [低][検証] `kernels/relaxed/int8.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1925.3.1 [低][テスト] `kernels/relaxed/int8.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1925.3.2 [低][ベンチマーク] `kernels/relaxed/int8.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1926 [低][WASM][カーネル] `kernels/relaxed/signs.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1926.1 [低][WASM] `kernels/relaxed/signs.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1926.1.1 [低][WASM] `kernels/relaxed/signs.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1926.1.2 [低][性能] `kernels/relaxed/signs.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1926.2 [低][WASM] `kernels/relaxed/signs.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1926.2.1 [低][WASM] `kernels/relaxed/signs.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1926.2.2 [低][性能] `kernels/relaxed/signs.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1926.3 [低][検証] `kernels/relaxed/signs.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1926.3.1 [低][テスト] `kernels/relaxed/signs.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1926.3.2 [低][ベンチマーク] `kernels/relaxed/signs.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1927 [低][WASM][カーネル] `kernels/relaxed/six.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1927.1 [低][WASM] `kernels/relaxed/six.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1927.1.1 [低][WASM] `kernels/relaxed/six.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1927.1.2 [低][性能] `kernels/relaxed/six.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1927.2 [低][WASM] `kernels/relaxed/six.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1927.2.1 [低][WASM] `kernels/relaxed/six.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1927.2.2 [低][性能] `kernels/relaxed/six.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1927.3 [低][検証] `kernels/relaxed/six.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1927.3.1 [低][テスト] `kernels/relaxed/six.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1927.3.2 [低][ベンチマーク] `kernels/relaxed/six.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1928 [低][WASM][カーネル] `kernels/signs.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1928.1 [低][WASM] `kernels/signs.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1928.1.1 [低][WASM] `kernels/signs.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1928.1.2 [低][性能] `kernels/signs.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1928.2 [低][WASM] `kernels/signs.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1928.2.1 [低][WASM] `kernels/signs.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1928.2.2 [低][性能] `kernels/signs.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1928.3 [低][検証] `kernels/signs.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1928.3.1 [低][テスト] `kernels/signs.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1928.3.2 [低][ベンチマーク] `kernels/signs.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1929 [低][WASM][カーネル] `kernels/six.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1929.1 [低][WASM] `kernels/six.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1929.1.1 [低][WASM] `kernels/six.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1929.1.2 [低][性能] `kernels/six.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1929.2 [低][WASM] `kernels/six.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1929.2.1 [低][WASM] `kernels/six.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1929.2.2 [低][性能] `kernels/six.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1929.3 [低][検証] `kernels/six.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1929.3.1 [低][テスト] `kernels/six.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1929.3.2 [低][ベンチマーク] `kernels/six.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1930 [低][WASM][カーネル] `kernels/ternary.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1930.1 [低][WASM] `kernels/ternary.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1930.1.1 [低][WASM] `kernels/ternary.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1930.1.2 [低][性能] `kernels/ternary.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1930.2 [低][WASM] `kernels/ternary.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1930.2.1 [低][WASM] `kernels/ternary.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1930.2.2 [低][性能] `kernels/ternary.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1930.3 [低][検証] `kernels/ternary.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1930.3.1 [低][テスト] `kernels/ternary.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1930.3.2 [低][ベンチマーク] `kernels/ternary.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1931 [低][WASM][カーネル] `kernels/wasm64.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
  - [ ] T1931.1 [低][WASM] `kernels/wasm64.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1931.1.1 [低][WASM] `kernels/wasm64.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1931.1.2 [低][性能] `kernels/wasm64.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1931.2 [低][WASM] `kernels/wasm64.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1931.2.1 [低][WASM] `kernels/wasm64.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1931.2.2 [低][性能] `kernels/wasm64.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1931.3 [低][検証] `kernels/wasm64.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1931.3.1 [低][テスト] `kernels/wasm64.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1931.3.2 [低][ベンチマーク] `kernels/wasm64.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1981 [低][WASM][性能] WASM カーネル内での 64-bit 整数除算・剰余のシフト/ビットマスク置換によるループ高速化棚卸し — 未着手
  - [ ] T1981.1 [低][WASM] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1981.1.1 [低][WASM] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1981.1.2 [低][性能] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1981.2 [低][WASM] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1981.2.1 [低][WASM] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1981.2.2 [低][性能] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1981.3 [低][検証] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1981.3.1 [低][テスト] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1981.3.2 [低][ベンチマーク] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1982 [低][WASM][性能] WASM `memory.copy` / `memory.fill` バルクメモリ命令の有効化確認とクリア処理高速化 — 未着手
  - [ ] T1982.1 [低][WASM] `memory.copy` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1982.1.1 [低][WASM] `memory.copy` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1982.1.2 [低][性能] `memory.copy` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1982.2 [低][WASM] `memory.copy` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1982.2.1 [低][WASM] `memory.copy` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1982.2.2 [低][性能] `memory.copy` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1982.3 [低][検証] `memory.copy` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1982.3.1 [低][テスト] `memory.copy` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1982.3.2 [低][ベンチマーク] `memory.copy` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1983 [低][WASM][性能] WASM SIMD ロード/ストアのアライメントヒント明示化による ARM NEON / x86 AVX 翻訳効率向上検証 — 未着手
  - [ ] T1983.1 [低][WASM] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1983.1.1 [低][WASM] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1983.1.2 [低][性能] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1983.2 [低][WASM] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1983.2.1 [低][WASM] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1983.2.2 [低][性能] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1983.3 [低][検証] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1983.3.1 [低][テスト] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1983.3.2 [低][ベンチマーク] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1984 [低][WASM][テスト] Chrome V8 / Firefox SpiderMonkey / Safari JSC の 3 エンジン間での WASM SIMD 演算結果ビット一致度計測 — 未着手
  - [ ] T1984.1 [低][WASM] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1984.1.1 [低][WASM] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1984.1.2 [低][性能] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1984.2 [低][WASM] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1984.2.1 [低][WASM] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1984.2.2 [低][性能] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1984.3 [低][検証] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1984.3.1 [低][テスト] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1984.3.2 [低][ベンチマーク] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1985 [低][WASM][テスト] ネイティブ `simdkernel.so` と WASM `simdkernel_plain.wasm` の全関数出力一致回帰テスト — 未着手
  - [ ] T1985.1 [低][WASM] `simdkernel.so` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1985.1.1 [低][WASM] `simdkernel.so` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1985.1.2 [低][性能] `simdkernel.so` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1985.2 [低][WASM] `simdkernel.so` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1985.2.1 [低][WASM] `simdkernel.so` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1985.2.2 [低][性能] `simdkernel.so` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1985.3 [低][検証] `simdkernel.so` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1985.3.1 [低][テスト] `simdkernel.so` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1985.3.2 [低][ベンチマーク] `simdkernel.so` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1986 [低][WASM][メモリ] WASM スクラッチパッド（一時領域）のオフセット重なり検出アサーション（デバッグビルド用）追加 — 未着手
  - [ ] T1986.1 [低][WASM] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1986.1.1 [低][WASM] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1986.1.2 [低][性能] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1986.2 [低][WASM] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1986.2.1 [低][WASM] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1986.2.2 [低][性能] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1986.3 [低][検証] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1986.3.1 [低][テスト] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1986.3.2 [低][ベンチマーク] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバッファ（TLS 相当）のキャッシュライン偽共有（64B パディング）対策検証 — 未着手
  - [ ] T1987.1 [低][WASM] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1987.1.1 [低][WASM] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1987.1.2 [低][性能] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1987.2 [低][WASM] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1987.2.1 [低][WASM] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1987.2.2 [低][性能] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1987.3 [低][検証] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1987.3.1 [低][テスト] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1987.3.2 [低][ベンチマーク] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1988 [低][WASM][性能] WASM `ceilings` 計測の L1/L2/L3/DRAM 階層別帯域カーブ出力追加 — 未着手
  - [ ] T1988.1 [低][WASM] `ceilings` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1988.1.1 [低][WASM] `ceilings` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1988.1.2 [低][性能] `ceilings` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1988.2 [低][WASM] `ceilings` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1988.2.1 [低][WASM] `ceilings` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1988.2.2 [低][性能] `ceilings` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1988.3 [低][検証] `ceilings` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1988.3.1 [低][テスト] `ceilings` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1988.3.2 [低][ベンチマーク] `ceilings` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1989 [低][WASM][保守] AssemblyScript ソースの共通型・定数ヘッダ整理と重複ヘルパ削減 — 未着手
  - [ ] T1989.1 [低][WASM] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1989.1.1 [低][WASM] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1989.1.2 [低][性能] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1989.2 [低][WASM] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1989.2.1 [低][WASM] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1989.2.2 [低][性能] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1989.3 [低][検証] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1989.3.1 [低][テスト] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1989.3.2 [低][ベンチマーク] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1990 [低][WASM][テスト] WASM カーネル単体ベンチマークの回帰しきい値（前回比 -15% 警告）設定 — 未着手
  - [ ] T1990.1 [低][WASM] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1990.1.1 [低][WASM] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1990.1.2 [低][性能] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1990.2 [低][WASM] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1990.2.1 [低][WASM] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1990.2.2 [低][性能] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1990.3 [低][検証] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1990.3.1 [低][テスト] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1990.3.2 [低][ベンチマーク] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1991 [低][WASM][安定性] WASM `WebAssembly.instantiateStreaming` 失敗時（MIME タイプ不備サーバ）の `ArrayBuffer` フォールバック検証 — 未着手
  - [ ] T1991.1 [低][WASM] `WebAssembly.instantiateStreaming` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1991.1.1 [低][WASM] `WebAssembly.instantiateStreaming` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1991.1.2 [低][性能] `WebAssembly.instantiateStreaming` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1991.2 [低][WASM] `WebAssembly.instantiateStreaming` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1991.2.1 [低][WASM] `WebAssembly.instantiateStreaming` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1991.2.2 [低][性能] `WebAssembly.instantiateStreaming` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1991.3 [低][検証] `WebAssembly.instantiateStreaming` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1991.3.1 [低][テスト] `WebAssembly.instantiateStreaming` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1991.3.2 [低][ベンチマーク] `WebAssembly.instantiateStreaming` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1992 [低][WASM][性能] WASM 量子化デコードテーブル（ルックアップ表）の静的データ領域配置最適化とキャッシュ局所性確認 — 未着手
  - [ ] T1992.1 [低][WASM] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1992.1.1 [低][WASM] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1992.1.2 [低][性能] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1992.2 [低][WASM] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1992.2.1 [低][WASM] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1992.2.2 [低][性能] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1992.3 [低][検証] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1992.3.1 [低][テスト] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1992.3.2 [低][ベンチマーク] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1993 [低][WASM][精度] WASM サンプリングの極小温度（`temperature = 1e-6`）時のオーバーフロー回避（greedy 切替）検証 — 未着手
  - [ ] T1993.1 [低][WASM] `temperature = 1e-6` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1993.1.1 [低][WASM] `temperature = 1e-6` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1993.1.2 [低][性能] `temperature = 1e-6` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1993.2 [低][WASM] `temperature = 1e-6` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1993.2.1 [低][WASM] `temperature = 1e-6` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1993.2.2 [低][性能] `temperature = 1e-6` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1993.3 [低][検証] `temperature = 1e-6` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1993.3.1 [低][テスト] `temperature = 1e-6` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1993.3.2 [低][ベンチマーク] `temperature = 1e-6` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1994 [低][WASM][精度] WASM サンプリングの全トークン `-Infinity` マスク（文法制約矛盾）時の安全フォールバック検証 — 未着手
  - [ ] T1994.1 [低][WASM] `-Infinity` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1994.1.1 [低][WASM] `-Infinity` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1994.1.2 [低][性能] `-Infinity` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1994.2 [低][WASM] `-Infinity` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1994.2.1 [低][WASM] `-Infinity` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1994.2.2 [低][性能] `-Infinity` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1994.3 [低][検証] `-Infinity` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1994.3.1 [低][テスト] `-Infinity` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1994.3.2 [低][ベンチマーク] `-Infinity` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1995 [低][WASM][性能] WASM プロンプト事前充填のバッチサイズ（16 / 32 / 64）別 ARM64・x86_64 速度プロファイル更新 — 未着手
  - [ ] T1995.1 [低][WASM] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1995.1.1 [低][WASM] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1995.1.2 [低][性能] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1995.2 [低][WASM] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1995.2.1 [低][WASM] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1995.2.2 [低][性能] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1995.3 [低][検証] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1995.3.1 [低][テスト] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1995.3.2 [低][ベンチマーク] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1996 [低][WASM][ビルド] `kernels/build.py` の並列ビルド対応によるローカル全 21 バイナリ再生成時間短縮 — 未着手
  - [ ] T1996.1 [低][WASM] `kernels/build.py` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1996.1.1 [低][WASM] `kernels/build.py` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1996.1.2 [低][性能] `kernels/build.py` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1996.2 [低][WASM] `kernels/build.py` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1996.2.1 [低][WASM] `kernels/build.py` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1996.2.2 [低][性能] `kernels/build.py` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1996.3 [低][検証] `kernels/build.py` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1996.3.1 [低][テスト] `kernels/build.py` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1996.3.2 [低][ベンチマーク] `kernels/build.py` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1997 [低][WASM][テスト] WASM メモリ確保失敗時の JS 側クリーンアップと再試行可能性（別小型モデルへの切替）テスト — 未着手
  - [ ] T1997.1 [低][WASM] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1997.1.1 [低][WASM] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1997.1.2 [低][性能] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1997.2 [低][WASM] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1997.2.1 [低][WASM] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1997.2.2 [低][性能] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1997.3 [低][検証] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1997.3.1 [低][テスト] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1997.3.2 [低][ベンチマーク] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1998 [低][WASM][保守] `tests/kernels/` と `tests/kernels-browser/` の重複テストケース整理と網羅表作成 — 未着手
  - [ ] T1998.1 [低][WASM] `tests/kernels/` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1998.1.1 [低][WASM] `tests/kernels/` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1998.1.2 [低][性能] `tests/kernels/` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1998.2 [低][WASM] `tests/kernels/` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1998.2.1 [低][WASM] `tests/kernels/` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1998.2.2 [低][性能] `tests/kernels/` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1998.3 [低][検証] `tests/kernels/` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1998.3.1 [低][テスト] `tests/kernels/` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1998.3.2 [低][ベンチマーク] `tests/kernels/` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T1999 [低][WASM][ドキュメント] `docs/notes/adding/kernel.md` に WASM64・`wasm-opt` 予算・Relaxed SIMD 対称テスト手順を追記 — 未着手
  - [ ] T1999.1 [低][WASM] `docs/notes/adding/kernel.md` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T1999.1.1 [低][WASM] `docs/notes/adding/kernel.md` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T1999.1.2 [低][性能] `docs/notes/adding/kernel.md` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T1999.2 [低][WASM] `docs/notes/adding/kernel.md` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T1999.2.1 [低][WASM] `docs/notes/adding/kernel.md` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T1999.2.2 [低][性能] `docs/notes/adding/kernel.md` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T1999.3 [低][検証] `docs/notes/adding/kernel.md` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T1999.3.1 [低][テスト] `docs/notes/adding/kernel.md` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T1999.3.2 [低][ベンチマーク] `docs/notes/adding/kernel.md` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T2000 [低][WASM][検証] 全 21 WASM バイナリの `wasm-validate`（wabt / wasm-tools）完全準拠チェックを CI に追加 — 未着手
  - [ ] T2000.1 [低][WASM] `wasm-validate` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 未着手
    - [ ] T2000.1.1 [低][WASM] `wasm-validate` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 未着手
    - [ ] T2000.1.2 [低][性能] `wasm-validate` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 未着手
  - [ ] T2000.2 [低][WASM] `wasm-validate` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 未着手
    - [ ] T2000.2.1 [低][WASM] `wasm-validate` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 未着手
    - [ ] T2000.2.2 [低][性能] `wasm-validate` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 未着手
  - [ ] T2000.3 [低][検証] `wasm-validate` の精度・WASM64・クロスブラウザ回帰テスト固定 — 未着手
    - [ ] T2000.3.1 [低][テスト] `wasm-validate` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 未着手
    - [ ] T2000.3.2 [低][ベンチマーク] `wasm-validate` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 未着手
- [ ] T2002 [低][UI][保守] `src/page/answer.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2002.1 [低][UI] `src/page/answer.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2002.1.1 [低][モバイル] `src/page/answer.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2002.1.2 [低][a11y] `src/page/answer.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2002.2 [低][UI] `src/page/answer.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2002.2.1 [低][実装] `src/page/answer.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2002.2.2 [低][i18n] `src/page/answer.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2002.3 [低][検証] `src/page/answer.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2002.3.1 [低][テスト] `src/page/answer.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2002.3.2 [低][ブラウザ] `src/page/answer.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2003 [低][UI][保守] `src/page/asr-panel.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2003.1 [低][UI] `src/page/asr-panel.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2003.1.1 [低][モバイル] `src/page/asr-panel.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2003.1.2 [低][a11y] `src/page/asr-panel.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2003.2 [低][UI] `src/page/asr-panel.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2003.2.1 [低][実装] `src/page/asr-panel.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2003.2.2 [低][i18n] `src/page/asr-panel.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2003.3 [低][検証] `src/page/asr-panel.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2003.3.1 [低][テスト] `src/page/asr-panel.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2003.3.2 [低][ブラウザ] `src/page/asr-panel.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2008 [低][UI][保守] `src/page/choosing.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2008.1 [低][UI] `src/page/choosing.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2008.1.1 [低][モバイル] `src/page/choosing.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2008.1.2 [低][a11y] `src/page/choosing.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2008.2 [低][UI] `src/page/choosing.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2008.2.1 [低][実装] `src/page/choosing.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2008.2.2 [低][i18n] `src/page/choosing.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2008.3 [低][検証] `src/page/choosing.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2008.3.1 [低][テスト] `src/page/choosing.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2008.3.2 [低][ブラウザ] `src/page/choosing.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2009 [低][UI][保守] `src/page/code-interpreter.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2009.1 [低][UI] `src/page/code-interpreter.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2009.1.1 [低][モバイル] `src/page/code-interpreter.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2009.1.2 [低][a11y] `src/page/code-interpreter.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2009.2 [低][UI] `src/page/code-interpreter.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2009.2.1 [低][実装] `src/page/code-interpreter.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2009.2.2 [低][i18n] `src/page/code-interpreter.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2009.3 [低][検証] `src/page/code-interpreter.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2009.3.1 [低][テスト] `src/page/code-interpreter.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2009.3.2 [低][ブラウザ] `src/page/code-interpreter.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2010 [低][UI][保守] `src/page/compare.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2010.1 [低][UI] `src/page/compare.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2010.1.1 [低][モバイル] `src/page/compare.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2010.1.2 [低][a11y] `src/page/compare.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2010.2 [低][UI] `src/page/compare.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2010.2.1 [低][実装] `src/page/compare.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2010.2.2 [低][i18n] `src/page/compare.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2010.3 [低][検証] `src/page/compare.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2010.3.1 [低][テスト] `src/page/compare.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2010.3.2 [低][ブラウザ] `src/page/compare.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2012 [低][UI][保守] `src/page/components/ModelCard.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2012.1 [低][UI] `src/page/components/ModelCard.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2012.1.1 [低][モバイル] `src/page/components/ModelCard.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2012.1.2 [低][a11y] `src/page/components/ModelCard.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2012.2 [低][UI] `src/page/components/ModelCard.tsx` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2012.2.1 [低][実装] `src/page/components/ModelCard.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2012.2.2 [低][i18n] `src/page/components/ModelCard.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2012.3 [低][検証] `src/page/components/ModelCard.tsx` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2012.3.1 [低][テスト] `src/page/components/ModelCard.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2012.3.2 [低][ブラウザ] `src/page/components/ModelCard.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2013 [低][UI][保守] `src/page/components/ModelDetails.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2013.1 [低][UI] `src/page/components/ModelDetails.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2013.1.1 [低][モバイル] `src/page/components/ModelDetails.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2013.1.2 [低][a11y] `src/page/components/ModelDetails.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2013.2 [低][UI] `src/page/components/ModelDetails.tsx` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2013.2.1 [低][実装] `src/page/components/ModelDetails.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2013.2.2 [低][i18n] `src/page/components/ModelDetails.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2013.3 [低][検証] `src/page/components/ModelDetails.tsx` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2013.3.1 [低][テスト] `src/page/components/ModelDetails.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2013.3.2 [低][ブラウザ] `src/page/components/ModelDetails.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2016 [低][UI][保守] `src/page/components/OfflineBanner.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2016.1 [低][UI] `src/page/components/OfflineBanner.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2016.1.1 [低][モバイル] `src/page/components/OfflineBanner.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2016.1.2 [低][a11y] `src/page/components/OfflineBanner.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2016.2 [低][UI] `src/page/components/OfflineBanner.tsx` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2016.2.1 [低][実装] `src/page/components/OfflineBanner.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2016.2.2 [低][i18n] `src/page/components/OfflineBanner.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2016.3 [低][検証] `src/page/components/OfflineBanner.tsx` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2016.3.1 [低][テスト] `src/page/components/OfflineBanner.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2016.3.2 [低][ブラウザ] `src/page/components/OfflineBanner.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2017 [低][UI][保守] `src/page/components/StatusIndicator.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2017.1 [低][UI] `src/page/components/StatusIndicator.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2017.1.1 [低][モバイル] `src/page/components/StatusIndicator.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2017.1.2 [低][a11y] `src/page/components/StatusIndicator.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2017.2 [低][UI] `src/page/components/StatusIndicator.tsx` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2017.2.1 [低][実装] `src/page/components/StatusIndicator.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2017.2.2 [低][i18n] `src/page/components/StatusIndicator.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2017.3 [低][検証] `src/page/components/StatusIndicator.tsx` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2017.3.1 [低][テスト] `src/page/components/StatusIndicator.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2017.3.2 [低][ブラウザ] `src/page/components/StatusIndicator.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2019 [低][UI][保守] `src/page/context-meter.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2019.1 [低][UI] `src/page/context-meter.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2019.1.1 [低][モバイル] `src/page/context-meter.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2019.1.2 [低][a11y] `src/page/context-meter.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2019.2 [低][UI] `src/page/context-meter.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2019.2.1 [低][実装] `src/page/context-meter.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2019.2.2 [低][i18n] `src/page/context-meter.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2019.3 [低][検証] `src/page/context-meter.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2019.3.1 [低][テスト] `src/page/context-meter.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2019.3.2 [低][ブラウザ] `src/page/context-meter.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2021 [低][UI][保守] `src/page/decide.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2021.1 [低][UI] `src/page/decide.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2021.1.1 [低][モバイル] `src/page/decide.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2021.1.2 [低][a11y] `src/page/decide.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2021.2 [低][UI] `src/page/decide.tsx` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2021.2.1 [低][実装] `src/page/decide.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2021.2.2 [低][i18n] `src/page/decide.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2021.3 [低][検証] `src/page/decide.tsx` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2021.3.1 [低][テスト] `src/page/decide.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2021.3.2 [低][ブラウザ] `src/page/decide.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2022 [低][UI][保守] `src/page/diagnostics.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2022.1 [低][UI] `src/page/diagnostics.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2022.1.1 [低][モバイル] `src/page/diagnostics.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2022.1.2 [低][a11y] `src/page/diagnostics.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2022.2 [低][UI] `src/page/diagnostics.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2022.2.1 [低][実装] `src/page/diagnostics.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2022.2.2 [低][i18n] `src/page/diagnostics.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2022.3 [低][検証] `src/page/diagnostics.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2022.3.1 [低][テスト] `src/page/diagnostics.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2022.3.2 [低][ブラウザ] `src/page/diagnostics.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2023 [低][UI][保守] `src/page/dom.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2023.1 [低][UI] `src/page/dom.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2023.1.1 [低][モバイル] `src/page/dom.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2023.1.2 [低][a11y] `src/page/dom.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2023.2 [低][UI] `src/page/dom.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2023.2.1 [低][実装] `src/page/dom.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2023.2.2 [低][i18n] `src/page/dom.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2023.3 [低][検証] `src/page/dom.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2023.3.1 [低][テスト] `src/page/dom.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2023.3.2 [低][ブラウザ] `src/page/dom.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2027 [低][UI][保守] `src/page/fields.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2027.1 [低][UI] `src/page/fields.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2027.1.1 [低][モバイル] `src/page/fields.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2027.1.2 [低][a11y] `src/page/fields.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2027.2 [低][UI] `src/page/fields.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2027.2.1 [低][実装] `src/page/fields.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2027.2.2 [低][i18n] `src/page/fields.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2027.3 [低][検証] `src/page/fields.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2027.3.1 [低][テスト] `src/page/fields.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2027.3.2 [低][ブラウザ] `src/page/fields.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2028 [低][UI][保守] `src/page/first.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2028.1 [低][UI] `src/page/first.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2028.1.1 [低][モバイル] `src/page/first.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2028.1.2 [低][a11y] `src/page/first.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2028.2 [低][UI] `src/page/first.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2028.2.1 [低][実装] `src/page/first.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2028.2.2 [低][i18n] `src/page/first.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2028.3 [低][検証] `src/page/first.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2028.3.1 [低][テスト] `src/page/first.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2028.3.2 [低][ブラウザ] `src/page/first.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2030 [低][UI][保守] `src/page/heard.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2030.1 [低][UI] `src/page/heard.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2030.1.1 [低][モバイル] `src/page/heard.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2030.1.2 [低][a11y] `src/page/heard.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2030.2 [低][UI] `src/page/heard.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2030.2.1 [低][実装] `src/page/heard.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2030.2.2 [低][i18n] `src/page/heard.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2030.3 [低][検証] `src/page/heard.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2030.3.1 [低][テスト] `src/page/heard.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2030.3.2 [低][ブラウザ] `src/page/heard.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2031 [低][UI][保守] `src/page/hf-mirror.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2031.1 [低][UI] `src/page/hf-mirror.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2031.1.1 [低][モバイル] `src/page/hf-mirror.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2031.1.2 [低][a11y] `src/page/hf-mirror.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2031.2 [低][UI] `src/page/hf-mirror.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2031.2.1 [低][実装] `src/page/hf-mirror.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2031.2.2 [低][i18n] `src/page/hf-mirror.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2031.3 [低][検証] `src/page/hf-mirror.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2031.3.1 [低][テスト] `src/page/hf-mirror.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2031.3.2 [低][ブラウザ] `src/page/hf-mirror.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2035 [低][UI][保守] `src/page/isolation.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2035.1 [低][UI] `src/page/isolation.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2035.1.1 [低][モバイル] `src/page/isolation.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2035.1.2 [低][a11y] `src/page/isolation.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2035.2 [低][UI] `src/page/isolation.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2035.2.1 [低][実装] `src/page/isolation.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2035.2.2 [低][i18n] `src/page/isolation.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2035.3 [低][検証] `src/page/isolation.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2035.3.1 [低][テスト] `src/page/isolation.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2035.3.2 [低][ブラウザ] `src/page/isolation.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2036 [低][UI][保守] `src/page/lines.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2036.1 [低][UI] `src/page/lines.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2036.1.1 [低][モバイル] `src/page/lines.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2036.1.2 [低][a11y] `src/page/lines.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2036.2 [低][UI] `src/page/lines.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2036.2.1 [低][実装] `src/page/lines.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2036.2.2 [低][i18n] `src/page/lines.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2036.3 [低][検証] `src/page/lines.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2036.3.1 [低][テスト] `src/page/lines.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2036.3.2 [低][ブラウザ] `src/page/lines.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2038 [低][UI][保守] `src/page/local-loader.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2038.1 [低][UI] `src/page/local-loader.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2038.1.1 [低][モバイル] `src/page/local-loader.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2038.1.2 [低][a11y] `src/page/local-loader.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2038.2 [低][UI] `src/page/local-loader.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2038.2.1 [低][実装] `src/page/local-loader.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2038.2.2 [低][i18n] `src/page/local-loader.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2038.3 [低][検証] `src/page/local-loader.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2038.3.1 [低][テスト] `src/page/local-loader.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2038.3.2 [低][ブラウザ] `src/page/local-loader.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2039 [低][UI][保守] `src/page/lora.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2039.1 [低][UI] `src/page/lora.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2039.1.1 [低][モバイル] `src/page/lora.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2039.1.2 [低][a11y] `src/page/lora.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2039.2 [低][UI] `src/page/lora.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2039.2.1 [低][実装] `src/page/lora.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2039.2.2 [低][i18n] `src/page/lora.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2039.3 [低][検証] `src/page/lora.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2039.3.1 [低][テスト] `src/page/lora.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2039.3.2 [低][ブラウザ] `src/page/lora.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2041 [低][UI][保守] `src/page/markdown-enhance.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2041.1 [低][UI] `src/page/markdown-enhance.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2041.1.1 [低][モバイル] `src/page/markdown-enhance.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2041.1.2 [低][a11y] `src/page/markdown-enhance.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2041.2 [低][UI] `src/page/markdown-enhance.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2041.2.1 [低][実装] `src/page/markdown-enhance.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2041.2.2 [低][i18n] `src/page/markdown-enhance.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2041.3 [低][検証] `src/page/markdown-enhance.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2041.3.1 [低][テスト] `src/page/markdown-enhance.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2041.3.2 [低][ブラウザ] `src/page/markdown-enhance.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2042 [低][UI][保守] `src/page/markdown.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2042.1 [低][UI] `src/page/markdown.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2042.1.1 [低][モバイル] `src/page/markdown.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2042.1.2 [低][a11y] `src/page/markdown.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2042.2 [低][UI] `src/page/markdown.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2042.2.1 [低][実装] `src/page/markdown.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2042.2.2 [低][i18n] `src/page/markdown.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2042.3 [低][検証] `src/page/markdown.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2042.3.1 [低][テスト] `src/page/markdown.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2042.3.2 [低][ブラウザ] `src/page/markdown.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2045 [低][UI][保守] `src/page/multitab-locks.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2045.1 [低][UI] `src/page/multitab-locks.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2045.1.1 [低][モバイル] `src/page/multitab-locks.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2045.1.2 [低][a11y] `src/page/multitab-locks.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2045.2 [低][UI] `src/page/multitab-locks.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2045.2.1 [低][実装] `src/page/multitab-locks.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2045.2.2 [低][i18n] `src/page/multitab-locks.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2045.3 [低][検証] `src/page/multitab-locks.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2045.3.1 [低][テスト] `src/page/multitab-locks.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2045.3.2 [低][ブラウザ] `src/page/multitab-locks.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2047 [低][UI][保守] `src/page/offline.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2047.1 [低][UI] `src/page/offline.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2047.1.1 [低][モバイル] `src/page/offline.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2047.1.2 [低][a11y] `src/page/offline.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2047.2 [低][UI] `src/page/offline.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2047.2.1 [低][実装] `src/page/offline.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2047.2.2 [低][i18n] `src/page/offline.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2047.3 [低][検証] `src/page/offline.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2047.3.1 [低][テスト] `src/page/offline.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2047.3.2 [低][ブラウザ] `src/page/offline.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2049 [低][UI][保守] `src/page/opening.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2049.1 [低][UI] `src/page/opening.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2049.1.1 [低][モバイル] `src/page/opening.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2049.1.2 [低][a11y] `src/page/opening.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2049.2 [低][UI] `src/page/opening.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2049.2.1 [低][実装] `src/page/opening.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2049.2.2 [低][i18n] `src/page/opening.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2049.3 [低][検証] `src/page/opening.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2049.3.1 [低][テスト] `src/page/opening.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2049.3.2 [低][ブラウザ] `src/page/opening.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2051 [低][UI][保守] `src/page/parameters.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2051.1 [低][UI] `src/page/parameters.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2051.1.1 [低][モバイル] `src/page/parameters.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2051.1.2 [低][a11y] `src/page/parameters.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2051.2 [低][UI] `src/page/parameters.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2051.2.1 [低][実装] `src/page/parameters.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2051.2.2 [低][i18n] `src/page/parameters.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2051.3 [低][検証] `src/page/parameters.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2051.3.1 [低][テスト] `src/page/parameters.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2051.3.2 [低][ブラウザ] `src/page/parameters.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2052 [低][UI][保守] `src/page/persistence.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2052.1 [低][UI] `src/page/persistence.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2052.1.1 [低][モバイル] `src/page/persistence.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2052.1.2 [低][a11y] `src/page/persistence.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2052.2 [低][UI] `src/page/persistence.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2052.2.1 [低][実装] `src/page/persistence.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2052.2.2 [低][i18n] `src/page/persistence.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2052.3 [低][検証] `src/page/persistence.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2052.3.1 [低][テスト] `src/page/persistence.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2052.3.2 [低][ブラウザ] `src/page/persistence.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2053 [低][UI][保守] `src/page/picker-state.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2053.1 [低][UI] `src/page/picker-state.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2053.1.1 [低][モバイル] `src/page/picker-state.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2053.1.2 [低][a11y] `src/page/picker-state.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2053.2 [低][UI] `src/page/picker-state.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2053.2.1 [低][実装] `src/page/picker-state.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2053.2.2 [低][i18n] `src/page/picker-state.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2053.3 [低][検証] `src/page/picker-state.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2053.3.1 [低][テスト] `src/page/picker-state.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2053.3.2 [低][ブラウザ] `src/page/picker-state.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2057 [低][UI][保守] `src/page/recovery.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2057.1 [低][UI] `src/page/recovery.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2057.1.1 [低][モバイル] `src/page/recovery.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2057.1.2 [低][a11y] `src/page/recovery.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2057.2 [低][UI] `src/page/recovery.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2057.2.1 [低][実装] `src/page/recovery.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2057.2.2 [低][i18n] `src/page/recovery.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2057.3 [低][検証] `src/page/recovery.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2057.3.1 [低][テスト] `src/page/recovery.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2057.3.2 [低][ブラウザ] `src/page/recovery.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2058 [低][UI][保守] `src/page/remaining.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2058.1 [低][UI] `src/page/remaining.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2058.1.1 [低][モバイル] `src/page/remaining.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2058.1.2 [低][a11y] `src/page/remaining.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2058.2 [低][UI] `src/page/remaining.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2058.2.1 [低][実装] `src/page/remaining.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2058.2.2 [低][i18n] `src/page/remaining.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2058.3 [低][検証] `src/page/remaining.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2058.3.1 [低][テスト] `src/page/remaining.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2058.3.2 [低][ブラウザ] `src/page/remaining.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2062 [低][UI][保守] `src/page/shiki-langs.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2062.1 [低][UI] `src/page/shiki-langs.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2062.1.1 [低][モバイル] `src/page/shiki-langs.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2062.1.2 [低][a11y] `src/page/shiki-langs.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2062.2 [低][UI] `src/page/shiki-langs.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2062.2.1 [低][実装] `src/page/shiki-langs.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2062.2.2 [低][i18n] `src/page/shiki-langs.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2062.3 [低][検証] `src/page/shiki-langs.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2062.3.1 [低][テスト] `src/page/shiki-langs.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2062.3.2 [低][ブラウザ] `src/page/shiki-langs.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2063 [低][UI][保守] `src/page/shortcuts.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2063.1 [低][UI] `src/page/shortcuts.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2063.1.1 [低][モバイル] `src/page/shortcuts.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2063.1.2 [低][a11y] `src/page/shortcuts.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2063.2 [低][UI] `src/page/shortcuts.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2063.2.1 [低][実装] `src/page/shortcuts.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2063.2.2 [低][i18n] `src/page/shortcuts.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2063.3 [低][検証] `src/page/shortcuts.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2063.3.1 [低][テスト] `src/page/shortcuts.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2063.3.2 [低][ブラウザ] `src/page/shortcuts.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2064 [低][UI][保守] `src/page/store.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2064.1 [低][UI] `src/page/store.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2064.1.1 [低][モバイル] `src/page/store.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2064.1.2 [低][a11y] `src/page/store.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2064.2 [低][UI] `src/page/store.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2064.2.1 [低][実装] `src/page/store.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2064.2.2 [低][i18n] `src/page/store.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2064.3 [低][検証] `src/page/store.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2064.3.1 [低][テスト] `src/page/store.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2064.3.2 [低][ブラウザ] `src/page/store.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2067 [低][UI][保守] `src/page/target.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2067.1 [低][UI] `src/page/target.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2067.1.1 [低][モバイル] `src/page/target.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2067.1.2 [低][a11y] `src/page/target.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2067.2 [低][UI] `src/page/target.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2067.2.1 [低][実装] `src/page/target.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2067.2.2 [低][i18n] `src/page/target.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2067.3 [低][検証] `src/page/target.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2067.3.1 [低][テスト] `src/page/target.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2067.3.2 [低][ブラウザ] `src/page/target.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2068 [低][UI][保守] `src/page/thermal-badge.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2068.1 [低][UI] `src/page/thermal-badge.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2068.1.1 [低][モバイル] `src/page/thermal-badge.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2068.1.2 [低][a11y] `src/page/thermal-badge.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2068.2 [低][UI] `src/page/thermal-badge.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2068.2.1 [低][実装] `src/page/thermal-badge.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2068.2.2 [低][i18n] `src/page/thermal-badge.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2068.3 [低][検証] `src/page/thermal-badge.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2068.3.1 [低][テスト] `src/page/thermal-badge.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2068.3.2 [低][ブラウザ] `src/page/thermal-badge.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2069 [低][UI][保守] `src/page/thought.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2069.1 [低][UI] `src/page/thought.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2069.1.1 [低][モバイル] `src/page/thought.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2069.1.2 [低][a11y] `src/page/thought.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2069.2 [低][UI] `src/page/thought.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2069.2.1 [低][実装] `src/page/thought.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2069.2.2 [低][i18n] `src/page/thought.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2069.3 [低][検証] `src/page/thought.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2069.3.1 [低][テスト] `src/page/thought.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2069.3.2 [低][ブラウザ] `src/page/thought.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2070 [低][UI][保守] `src/page/tool-card.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2070.1 [低][UI] `src/page/tool-card.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2070.1.1 [低][モバイル] `src/page/tool-card.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2070.1.2 [低][a11y] `src/page/tool-card.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2070.2 [低][UI] `src/page/tool-card.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2070.2.1 [低][実装] `src/page/tool-card.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2070.2.2 [低][i18n] `src/page/tool-card.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2070.3 [低][検証] `src/page/tool-card.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2070.3.1 [低][テスト] `src/page/tool-card.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2070.3.2 [低][ブラウザ] `src/page/tool-card.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2071 [低][UI][保守] `src/page/translating.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2071.1 [低][UI] `src/page/translating.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2071.1.1 [低][モバイル] `src/page/translating.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2071.1.2 [低][a11y] `src/page/translating.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2071.2 [低][UI] `src/page/translating.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2071.2.1 [低][実装] `src/page/translating.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2071.2.2 [低][i18n] `src/page/translating.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2071.3 [低][検証] `src/page/translating.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2071.3.1 [低][テスト] `src/page/translating.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2071.3.2 [低][ブラウザ] `src/page/translating.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2073 [低][UI][保守] `src/page/wake-guard.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2073.1 [低][UI] `src/page/wake-guard.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2073.1.1 [低][モバイル] `src/page/wake-guard.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2073.1.2 [低][a11y] `src/page/wake-guard.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2073.2 [低][UI] `src/page/wake-guard.ts` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2073.2.1 [低][実装] `src/page/wake-guard.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2073.2.2 [低][i18n] `src/page/wake-guard.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2073.3 [低][検証] `src/page/wake-guard.ts` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2073.3.1 [低][テスト] `src/page/wake-guard.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2073.3.2 [低][ブラウザ] `src/page/wake-guard.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2075 [低][カタログ][保守] `src/models/catalog.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2075.1 [低][カタログ] `src/models/catalog.ts` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2075.1.1 [低][検証] `src/models/catalog.ts` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2075.1.2 [低][ライセンス] `src/models/catalog.ts` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2075.2 [低][カタログ] `src/models/catalog.ts` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2075.2.1 [低][Python] `src/models/catalog.ts` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2075.2.2 [低][UI] `src/models/catalog.ts` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2075.3 [低][検証] `src/models/catalog.ts` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2075.3.1 [低][テスト] `src/models/catalog.ts` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2075.3.2 [低][CI] `src/models/catalog.ts` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2076 [低][カタログ][保守] `src/models/filled.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2076.1 [低][カタログ] `src/models/filled.ts` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2076.1.1 [低][検証] `src/models/filled.ts` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2076.1.2 [低][ライセンス] `src/models/filled.ts` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2076.2 [低][カタログ] `src/models/filled.ts` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2076.2.1 [低][Python] `src/models/filled.ts` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2076.2.2 [低][UI] `src/models/filled.ts` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2076.3 [低][検証] `src/models/filled.ts` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2076.3.1 [低][テスト] `src/models/filled.ts` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2076.3.2 [低][CI] `src/models/filled.ts` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2079 [低][カタログ][保守] `src/models/listed.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2079.1 [低][カタログ] `src/models/listed.ts` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2079.1.1 [低][検証] `src/models/listed.ts` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2079.1.2 [低][ライセンス] `src/models/listed.ts` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2079.2 [低][カタログ] `src/models/listed.ts` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2079.2.1 [低][Python] `src/models/listed.ts` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2079.2.2 [低][UI] `src/models/listed.ts` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2079.3 [低][検証] `src/models/listed.ts` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2079.3.1 [低][テスト] `src/models/listed.ts` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2079.3.2 [低][CI] `src/models/listed.ts` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2082 [低][カタログ][保守] `src/models/sampling.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2082.1 [低][カタログ] `src/models/sampling.ts` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2082.1.1 [低][検証] `src/models/sampling.ts` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2082.1.2 [低][ライセンス] `src/models/sampling.ts` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2082.2 [低][カタログ] `src/models/sampling.ts` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2082.2.1 [低][Python] `src/models/sampling.ts` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2082.2.2 [低][UI] `src/models/sampling.ts` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2082.3 [低][検証] `src/models/sampling.ts` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2082.3.1 [低][テスト] `src/models/sampling.ts` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2082.3.2 [低][CI] `src/models/sampling.ts` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2083 [低][CSS][保守] `src/styles/benchmark.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2083.1 [低][UI] `src/styles/benchmark.css` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2083.1.1 [低][モバイル] `src/styles/benchmark.css` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2083.1.2 [低][a11y] `src/styles/benchmark.css` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2083.2 [低][UI] `src/styles/benchmark.css` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2083.2.1 [低][実装] `src/styles/benchmark.css` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2083.2.2 [低][i18n] `src/styles/benchmark.css` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2083.3 [低][検証] `src/styles/benchmark.css` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2083.3.1 [低][テスト] `src/styles/benchmark.css` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2083.3.2 [低][ブラウザ] `src/styles/benchmark.css` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2085 [低][CSS][保守] `src/styles/decide.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2085.1 [低][UI] `src/styles/decide.css` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2085.1.1 [低][モバイル] `src/styles/decide.css` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2085.1.2 [低][a11y] `src/styles/decide.css` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2085.2 [低][UI] `src/styles/decide.css` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2085.2.1 [低][実装] `src/styles/decide.css` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2085.2.2 [低][i18n] `src/styles/decide.css` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2085.3 [低][検証] `src/styles/decide.css` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2085.3.1 [低][テスト] `src/styles/decide.css` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2085.3.2 [低][ブラウザ] `src/styles/decide.css` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2087 [低][CSS][保守] `src/styles/picker/detail.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2087.1 [低][UI] `src/styles/picker/detail.css` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2087.1.1 [低][モバイル] `src/styles/picker/detail.css` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2087.1.2 [低][a11y] `src/styles/picker/detail.css` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2087.2 [低][UI] `src/styles/picker/detail.css` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2087.2.1 [低][実装] `src/styles/picker/detail.css` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2087.2.2 [低][i18n] `src/styles/picker/detail.css` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2087.3 [低][検証] `src/styles/picker/detail.css` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2087.3.1 [低][テスト] `src/styles/picker/detail.css` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2087.3.2 [低][ブラウザ] `src/styles/picker/detail.css` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2090 [低][CSS][保守] `src/styles/picker.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2090.1 [低][UI] `src/styles/picker.css` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2090.1.1 [低][モバイル] `src/styles/picker.css` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2090.1.2 [低][a11y] `src/styles/picker.css` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2090.2 [低][UI] `src/styles/picker.css` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2090.2.1 [低][実装] `src/styles/picker.css` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2090.2.2 [低][i18n] `src/styles/picker.css` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2090.3 [低][検証] `src/styles/picker.css` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2090.3.1 [低][テスト] `src/styles/picker.css` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2090.3.2 [低][ブラウザ] `src/styles/picker.css` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2091 [低][CSS][保守] `src/styles/tokens.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
  - [ ] T2091.1 [低][UI] `src/styles/tokens.css` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2091.1.1 [低][モバイル] `src/styles/tokens.css` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2091.1.2 [低][a11y] `src/styles/tokens.css` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2091.2 [低][UI] `src/styles/tokens.css` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2091.2.1 [低][実装] `src/styles/tokens.css` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2091.2.2 [低][i18n] `src/styles/tokens.css` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2091.3 [低][検証] `src/styles/tokens.css` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2091.3.1 [低][テスト] `src/styles/tokens.css` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2091.3.2 [低][ブラウザ] `src/styles/tokens.css` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮小（システム文字サイズ 200% ズーム）時のレイアウト破綻ゼロ検証 — 未着手
  - [ ] T2099.1 [低][UI] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2099.1.1 [低][モバイル] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2099.1.2 [低][a11y] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2099.2 [低][UI] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2099.2.1 [低][実装] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2099.2.2 [低][i18n] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2099.3 [低][検証] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2099.3.1 [低][テスト] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2099.3.2 [低][ブラウザ] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2100 [低][UI][テスト] 全 UI コンポーネント（Preact TSX 7 ファイル）の単体レンダリング・イベント契約テスト拡充 — 未着手
  - [ ] T2100.1 [低][UI] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2100.1.1 [低][モバイル] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2100.1.2 [低][a11y] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2100.2 [低][UI] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2100.2.1 [低][実装] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2100.2.2 [低][i18n] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2100.3 [低][検証] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2100.3.1 [低][テスト] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2100.3.2 [低][ブラウザ] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2195 [低][品質][保守] 未使用の型定義・インターフェース・enum メンバーの自動検出と清掃 — 未着手
  - [ ] T2195.1 [低][監査] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の該当箇所全数抽出とリスク分類 — 未着手
    - [ ] T2195.1.1 [低][分析] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 未着手
    - [ ] T2195.1.2 [低][設計] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 未着手
  - [ ] T2195.2 [低][実装] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 のリファクタリング適用とラチェット更新 — 未着手
    - [ ] T2195.2.1 [低][実装] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 未着手
    - [ ] T2195.2.2 [低][ゲート] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 未着手
  - [ ] T2195.3 [低][検証] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の全型チェック・契約テスト・ビルド通過確認 — 未着手
    - [ ] T2195.3.1 [低][テスト] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 未着手
    - [ ] T2195.3.2 [低][ビルド] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 未着手
- [ ] T2196 [低][品質][保守] エラーコード定数表（`src/runtime/failure.ts`）と Python 側エラー種別の 1 対 1 対応テスト — 未着手
  - [ ] T2196.1 [低][監査] `src/runtime/failure.ts` の該当箇所全数抽出とリスク分類 — 未着手
    - [ ] T2196.1.1 [低][分析] `src/runtime/failure.ts` の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 未着手
    - [ ] T2196.1.2 [低][設計] `src/runtime/failure.ts` の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 未着手
  - [ ] T2196.2 [低][実装] `src/runtime/failure.ts` のリファクタリング適用とラチェット更新 — 未着手
    - [ ] T2196.2.1 [低][実装] `src/runtime/failure.ts` の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 未着手
    - [ ] T2196.2.2 [低][ゲート] `src/runtime/failure.ts` の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 未着手
  - [ ] T2196.3 [低][検証] `src/runtime/failure.ts` の全型チェック・契約テスト・ビルド通過確認 — 未着手
    - [ ] T2196.3.1 [低][テスト] `src/runtime/failure.ts` の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 未着手
    - [ ] T2196.3.2 [低][ビルド] `src/runtime/failure.ts` の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 未着手
- [ ] T2197 [低][品質][保守] 浮動小数点比較での厳密等号（`===`）と `Number.isFinite` 欠落箇所の静的監査 — 未着手
  - [ ] T2197.1 [低][監査] `===` の該当箇所全数抽出とリスク分類 — 未着手
    - [ ] T2197.1.1 [低][分析] `===` の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 未着手
    - [ ] T2197.1.2 [低][設計] `===` の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 未着手
  - [ ] T2197.2 [低][実装] `===` のリファクタリング適用とラチェット更新 — 未着手
    - [ ] T2197.2.1 [低][実装] `===` の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 未着手
    - [ ] T2197.2.2 [低][ゲート] `===` の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 未着手
  - [ ] T2197.3 [低][検証] `===` の全型チェック・契約テスト・ビルド通過確認 — 未着手
    - [ ] T2197.3.1 [低][テスト] `===` の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 未着手
    - [ ] T2197.3.2 [低][ビルド] `===` の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 未着手
- [ ] T2198 [低][品質][保守] `Object.fromEntries` / 動的キーアクセスに対するプロトタイプ汚染防御（`Object.hasOwn` / `Map` 化）監査 — 未着手
  - [ ] T2198.1 [低][監査] `Object.fromEntries` の該当箇所全数抽出とリスク分類 — 未着手
    - [ ] T2198.1.1 [低][分析] `Object.fromEntries` の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 未着手
    - [ ] T2198.1.2 [低][設計] `Object.fromEntries` の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 未着手
  - [ ] T2198.2 [低][実装] `Object.fromEntries` のリファクタリング適用とラチェット更新 — 未着手
    - [ ] T2198.2.1 [低][実装] `Object.fromEntries` の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 未着手
    - [ ] T2198.2.2 [低][ゲート] `Object.fromEntries` の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 未着手
  - [ ] T2198.3 [低][検証] `Object.fromEntries` の全型チェック・契約テスト・ビルド通過確認 — 未着手
    - [ ] T2198.3.1 [低][テスト] `Object.fromEntries` の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 未着手
    - [ ] T2198.3.2 [低][ビルド] `Object.fromEntries` の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 未着手
- [ ] T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化によるホットパスでの再生成排除監査 — 未着手
  - [ ] T2199.1 [低][監査] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の該当箇所全数抽出とリスク分類 — 未着手
    - [ ] T2199.1.1 [低][分析] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 未着手
    - [ ] T2199.1.2 [低][設計] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 未着手
  - [ ] T2199.2 [低][実装] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 のリファクタリング適用とラチェット更新 — 未着手
    - [ ] T2199.2.1 [低][実装] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 未着手
    - [ ] T2199.2.2 [低][ゲート] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 未着手
  - [ ] T2199.3 [低][検証] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の全型チェック・契約テスト・ビルド通過確認 — 未着手
    - [ ] T2199.3.1 [低][テスト] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 未着手
    - [ ] T2199.3.2 [低][ビルド] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 未着手
- [ ] T2200 [低][品質][保守] 全 `console.log` / `console.debug` 本番残存箇所の監査と診断ログレベル統一 — 未着手
  - [ ] T2200.1 [低][監査] `console.log` の該当箇所全数抽出とリスク分類 — 未着手
    - [ ] T2200.1.1 [低][分析] `console.log` の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 未着手
    - [ ] T2200.1.2 [低][設計] `console.log` の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 未着手
  - [ ] T2200.2 [低][実装] `console.log` のリファクタリング適用とラチェット更新 — 未着手
    - [ ] T2200.2.1 [低][実装] `console.log` の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 未着手
    - [ ] T2200.2.2 [低][ゲート] `console.log` の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 未着手
  - [ ] T2200.3 [低][検証] `console.log` の全型チェック・契約テスト・ビルド通過確認 — 未着手
    - [ ] T2200.3.1 [低][テスト] `console.log` の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 未着手
    - [ ] T2200.3.2 [低][ビルド] `console.log` の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 未着手
- [ ] T2367 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/ceilings.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2367.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/ceilings.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2367.1.1 [低][分析] `src/runtime/benchmark/gpu/ceilings.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2367.1.2 [低][設計] `src/runtime/benchmark/gpu/ceilings.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2367.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/ceilings.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2367.2.1 [低][実装] `src/runtime/benchmark/gpu/ceilings.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2367.2.2 [低][整合] `src/runtime/benchmark/gpu/ceilings.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2367.3 [低][検証] `src/runtime/benchmark/gpu/ceilings.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2367.3.1 [低][テスト] `src/runtime/benchmark/gpu/ceilings.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2367.3.2 [低][CI] `src/runtime/benchmark/gpu/ceilings.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2372 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/halves.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2372.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/halves.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2372.1.1 [低][分析] `src/runtime/benchmark/gpu/halves.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2372.1.2 [低][設計] `src/runtime/benchmark/gpu/halves.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2372.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/halves.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2372.2.1 [低][実装] `src/runtime/benchmark/gpu/halves.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2372.2.2 [低][整合] `src/runtime/benchmark/gpu/halves.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2372.3 [低][検証] `src/runtime/benchmark/gpu/halves.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2372.3.1 [低][テスト] `src/runtime/benchmark/gpu/halves.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2372.3.2 [低][CI] `src/runtime/benchmark/gpu/halves.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2375 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/layerparts-types.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2375.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/layerparts-types.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2375.1.1 [低][分析] `src/runtime/benchmark/gpu/layerparts-types.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2375.1.2 [低][設計] `src/runtime/benchmark/gpu/layerparts-types.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2375.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/layerparts-types.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2375.2.1 [低][実装] `src/runtime/benchmark/gpu/layerparts-types.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2375.2.2 [低][整合] `src/runtime/benchmark/gpu/layerparts-types.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2375.3 [低][検証] `src/runtime/benchmark/gpu/layerparts-types.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2375.3.1 [低][テスト] `src/runtime/benchmark/gpu/layerparts-types.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2375.3.2 [低][CI] `src/runtime/benchmark/gpu/layerparts-types.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2377 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/matvec.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2377.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/matvec.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2377.1.1 [低][分析] `src/runtime/benchmark/gpu/matvec.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2377.1.2 [低][設計] `src/runtime/benchmark/gpu/matvec.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2377.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/matvec.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2377.2.1 [低][実装] `src/runtime/benchmark/gpu/matvec.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2377.2.2 [低][整合] `src/runtime/benchmark/gpu/matvec.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2377.3 [低][検証] `src/runtime/benchmark/gpu/matvec.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2377.3.1 [低][テスト] `src/runtime/benchmark/gpu/matvec.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2377.3.2 [低][CI] `src/runtime/benchmark/gpu/matvec.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2378 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/models.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2378.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/models.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2378.1.1 [低][分析] `src/runtime/benchmark/gpu/models.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2378.1.2 [低][設計] `src/runtime/benchmark/gpu/models.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2378.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/models.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2378.2.1 [低][実装] `src/runtime/benchmark/gpu/models.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2378.2.2 [低][整合] `src/runtime/benchmark/gpu/models.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2378.3 [低][検証] `src/runtime/benchmark/gpu/models.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2378.3.1 [低][テスト] `src/runtime/benchmark/gpu/models.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2378.3.2 [低][CI] `src/runtime/benchmark/gpu/models.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2379 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/nan.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2379.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/nan.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2379.1.1 [低][分析] `src/runtime/benchmark/gpu/nan.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2379.1.2 [低][設計] `src/runtime/benchmark/gpu/nan.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2379.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/nan.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2379.2.1 [低][実装] `src/runtime/benchmark/gpu/nan.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2379.2.2 [低][整合] `src/runtime/benchmark/gpu/nan.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2379.3 [低][検証] `src/runtime/benchmark/gpu/nan.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2379.3.1 [低][テスト] `src/runtime/benchmark/gpu/nan.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2379.3.2 [低][CI] `src/runtime/benchmark/gpu/nan.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2380 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/prompt.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2380.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/prompt.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2380.1.1 [低][分析] `src/runtime/benchmark/gpu/prompt.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2380.1.2 [低][設計] `src/runtime/benchmark/gpu/prompt.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2380.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/prompt.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2380.2.1 [低][実装] `src/runtime/benchmark/gpu/prompt.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2380.2.2 [低][整合] `src/runtime/benchmark/gpu/prompt.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2380.3 [低][検証] `src/runtime/benchmark/gpu/prompt.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2380.3.1 [低][テスト] `src/runtime/benchmark/gpu/prompt.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2380.3.2 [低][CI] `src/runtime/benchmark/gpu/prompt.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2382 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2382.1 [低][ベンチマーク] `src/runtime/benchmark/gpu.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2382.1.1 [低][分析] `src/runtime/benchmark/gpu.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2382.1.2 [低][設計] `src/runtime/benchmark/gpu.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2382.2 [低][ベンチマーク] `src/runtime/benchmark/gpu.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2382.2.1 [低][実装] `src/runtime/benchmark/gpu.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2382.2.2 [低][整合] `src/runtime/benchmark/gpu.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2382.3 [低][検証] `src/runtime/benchmark/gpu.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2382.3.1 [低][テスト] `src/runtime/benchmark/gpu.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2382.3.2 [低][CI] `src/runtime/benchmark/gpu.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2383 [低][ベンチマーク][保守] `src/runtime/benchmark/madeup.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2383.1 [低][ベンチマーク] `src/runtime/benchmark/madeup.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2383.1.1 [低][分析] `src/runtime/benchmark/madeup.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2383.1.2 [低][設計] `src/runtime/benchmark/madeup.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2383.2 [低][ベンチマーク] `src/runtime/benchmark/madeup.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2383.2.1 [低][実装] `src/runtime/benchmark/madeup.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2383.2.2 [低][整合] `src/runtime/benchmark/madeup.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2383.3 [低][検証] `src/runtime/benchmark/madeup.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2383.3.1 [低][テスト] `src/runtime/benchmark/madeup.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2383.3.2 [低][CI] `src/runtime/benchmark/madeup.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2384 [低][ベンチマーク][保守] `src/runtime/benchmark/memory.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2384.1 [低][ベンチマーク] `src/runtime/benchmark/memory.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2384.1.1 [低][分析] `src/runtime/benchmark/memory.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2384.1.2 [低][設計] `src/runtime/benchmark/memory.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2384.2 [低][ベンチマーク] `src/runtime/benchmark/memory.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2384.2.1 [低][実装] `src/runtime/benchmark/memory.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2384.2.2 [低][整合] `src/runtime/benchmark/memory.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2384.3 [低][検証] `src/runtime/benchmark/memory.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2384.3.1 [低][テスト] `src/runtime/benchmark/memory.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2384.3.2 [低][CI] `src/runtime/benchmark/memory.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2386 [低][ベンチマーク][保守] `src/runtime/benchmark/reader.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2386.1 [低][ベンチマーク] `src/runtime/benchmark/reader.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2386.1.1 [低][分析] `src/runtime/benchmark/reader.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2386.1.2 [低][設計] `src/runtime/benchmark/reader.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2386.2 [低][ベンチマーク] `src/runtime/benchmark/reader.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2386.2.1 [低][実装] `src/runtime/benchmark/reader.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2386.2.2 [低][整合] `src/runtime/benchmark/reader.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2386.3 [低][検証] `src/runtime/benchmark/reader.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2386.3.1 [低][テスト] `src/runtime/benchmark/reader.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2386.3.2 [低][CI] `src/runtime/benchmark/reader.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2388 [低][ベンチマーク][保守] `src/runtime/benchmark/storage.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2388.1 [低][ベンチマーク] `src/runtime/benchmark/storage.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2388.1.1 [低][分析] `src/runtime/benchmark/storage.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2388.1.2 [低][設計] `src/runtime/benchmark/storage.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2388.2 [低][ベンチマーク] `src/runtime/benchmark/storage.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2388.2.1 [低][実装] `src/runtime/benchmark/storage.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2388.2.2 [低][整合] `src/runtime/benchmark/storage.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2388.3 [低][検証] `src/runtime/benchmark/storage.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2388.3.1 [低][テスト] `src/runtime/benchmark/storage.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2388.3.2 [低][CI] `src/runtime/benchmark/storage.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2389 [低][ベンチマーク][保守] `src/runtime/benchmark/waiter.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
  - [ ] T2389.1 [低][ベンチマーク] `src/runtime/benchmark/waiter.ts` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2389.1.1 [低][分析] `src/runtime/benchmark/waiter.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2389.1.2 [低][設計] `src/runtime/benchmark/waiter.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2389.2 [低][ベンチマーク] `src/runtime/benchmark/waiter.ts` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2389.2.1 [低][実装] `src/runtime/benchmark/waiter.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2389.2.2 [低][整合] `src/runtime/benchmark/waiter.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2389.3 [低][検証] `src/runtime/benchmark/waiter.ts` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2389.3.1 [低][テスト] `src/runtime/benchmark/waiter.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2389.3.2 [低][CI] `src/runtime/benchmark/waiter.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有用 Markdown 表ワンクリックコピー機能追加 — 未着手
  - [ ] T2395.1 [低][UI] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2395.1.1 [低][モバイル] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2395.1.2 [低][a11y] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2395.2 [低][UI] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2395.2.1 [低][実装] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2395.2.2 [低][i18n] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2395.3 [低][検証] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2395.3.1 [低][テスト] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2395.3.2 [低][ブラウザ] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / int8 / int6 / Q6_K / Q4_K / ternary / binary）の 1.5B〜3B 帯速度・メモリ・品質 3 軸比較更新 — 未着手
  - [ ] T2396.1 [低][ベンチマーク] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2396.1.1 [低][分析] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2396.1.2 [低][設計] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2396.2 [低][ベンチマーク] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2396.2.1 [低][実装] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2396.2.2 [低][整合] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2396.3 [低][検証] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2396.3.1 [低][テスト] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2396.3.2 [低][CI] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳（HTML / JS / Pyodide / WASM / Model / Shader compile）のウォーターフォール計測追加 — 未着手
  - [ ] T2397.1 [低][ベンチマーク] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2397.1.1 [低][分析] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2397.1.2 [低][設計] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2397.2 [低][ベンチマーク] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2397.2.1 [低][実装] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2397.2.2 [低][整合] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2397.3 [低][検証] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2397.3.1 [低][テスト] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2397.3.2 [低][CI] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャンク結合速度・キャッシュヒット時起動速度の継続ベンチ項目追加 — 未着手
  - [ ] T2398.1 [低][ベンチマーク] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2398.1.1 [低][分析] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2398.1.2 [低][設計] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2398.2 [低][ベンチマーク] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2398.2.1 [低][実装] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2398.2.2 [低][整合] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2398.3 [低][検証] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2398.3.1 [低][テスト] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2398.3.2 [低][CI] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像エンコード + LLM プリフィル + デコード）のエンドツーエンドレイテンシ計測追加 — 未着手
  - [ ] T2399.1 [低][ベンチマーク] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2399.1.1 [低][分析] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2399.1.2 [低][設計] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2399.2 [低][ベンチマーク] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2399.2.1 [低][実装] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2399.2.2 [低][整合] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2399.3 [低][検証] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2399.3.1 [低][テスト] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2399.3.2 [低][CI] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め込み + ハイブリッド検索 + 生成）のエンドツーエンドレイテンシ計測追加 — 未着手
  - [ ] T2400.1 [低][ベンチマーク] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2400.1.1 [低][分析] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2400.1.2 [低][設計] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2400.2 [低][ベンチマーク] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2400.2.1 [低][実装] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2400.2.2 [低][整合] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2400.3 [低][検証] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2400.3.1 [低][テスト] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2400.3.2 [低][CI] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2401 [低][カタログ][検証] カタログモデル `tiny-lm`（SB Intuitions tiny-lm 29M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2401.1 [低][カタログ] `tiny-lm` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2401.1.1 [低][検証] `tiny-lm` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2401.1.2 [低][ライセンス] `tiny-lm` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2401.2 [低][カタログ] `tiny-lm` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2401.2.1 [低][Python] `tiny-lm` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2401.2.2 [低][UI] `tiny-lm` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2401.3 [低][検証] `tiny-lm` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2401.3.1 [低][テスト] `tiny-lm` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2401.3.2 [低][CI] `tiny-lm` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2402 [低][カタログ][検証] カタログモデル `firefox-en-ja`（Mozilla Firefox Translations English → Japanese）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2402.1 [低][カタログ] `firefox-en-ja` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2402.1.1 [低][検証] `firefox-en-ja` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2402.1.2 [低][ライセンス] `firefox-en-ja` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2402.2 [低][カタログ] `firefox-en-ja` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2402.2.1 [低][Python] `firefox-en-ja` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2402.2.2 [低][UI] `firefox-en-ja` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2402.3 [低][検証] `firefox-en-ja` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2402.3.1 [低][テスト] `firefox-en-ja` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2402.3.2 [低][CI] `firefox-en-ja` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2403 [低][カタログ][検証] カタログモデル `firefox-ja-en-android`（Mozilla Firefox Translations Japanese → English (Android)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2403.1 [低][カタログ] `firefox-ja-en-android` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2403.1.1 [低][検証] `firefox-ja-en-android` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2403.1.2 [低][ライセンス] `firefox-ja-en-android` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2403.2 [低][カタログ] `firefox-ja-en-android` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2403.2.1 [低][Python] `firefox-ja-en-android` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2403.2.2 [低][UI] `firefox-ja-en-android` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2403.3 [低][検証] `firefox-ja-en-android` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2403.3.1 [低][テスト] `firefox-ja-en-android` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2403.3.2 [低][CI] `firefox-ja-en-android` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2404 [低][カタログ][検証] カタログモデル `firefox-ja-en`（Mozilla Firefox Translations Japanese → English (desktop)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2404.1 [低][カタログ] `firefox-ja-en` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2404.1.1 [低][検証] `firefox-ja-en` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2404.1.2 [低][ライセンス] `firefox-ja-en` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2404.2 [低][カタログ] `firefox-ja-en` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2404.2.1 [低][Python] `firefox-ja-en` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2404.2.2 [低][UI] `firefox-ja-en` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2404.3 [低][検証] `firefox-ja-en` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2404.3.1 [低][テスト] `firefox-ja-en` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2404.3.2 [低][CI] `firefox-ja-en` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2405 [低][カタログ][検証] カタログモデル `llm-jp-3-150m`（llm-jp-3 150M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2405.1 [低][カタログ] `llm-jp-3-150m` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2405.1.1 [低][検証] `llm-jp-3-150m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2405.1.2 [低][ライセンス] `llm-jp-3-150m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2405.2 [低][カタログ] `llm-jp-3-150m` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2405.2.1 [低][Python] `llm-jp-3-150m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2405.2.2 [低][UI] `llm-jp-3-150m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2405.3 [低][検証] `llm-jp-3-150m` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2405.3.1 [低][テスト] `llm-jp-3-150m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2405.3.2 [低][CI] `llm-jp-3-150m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2406 [低][カタログ][検証] カタログモデル `stories260K`（Andrej Karpathy TinyStories 260K）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2406.1 [低][カタログ] `stories260K` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2406.1.1 [低][検証] `stories260K` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2406.1.2 [低][ライセンス] `stories260K` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2406.2 [低][カタログ] `stories260K` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2406.2.1 [低][Python] `stories260K` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2406.2.2 [低][UI] `stories260K` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2406.3 [低][検証] `stories260K` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2406.3.1 [低][テスト] `stories260K` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2406.3.2 [低][CI] `stories260K` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2407 [低][カタログ][検証] カタログモデル `stories3_5M`（Ellis Hoag TinyStories 3.5M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2407.1 [低][カタログ] `stories3_5M` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2407.1.1 [低][検証] `stories3_5M` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2407.1.2 [低][ライセンス] `stories3_5M` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2407.2 [低][カタログ] `stories3_5M` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2407.2.1 [低][Python] `stories3_5M` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2407.2.2 [低][UI] `stories3_5M` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2407.3 [低][検証] `stories3_5M` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2407.3.1 [低][テスト] `stories3_5M` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2407.3.2 [低][CI] `stories3_5M` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2408 [低][カタログ][検証] カタログモデル `stories15M`（Andrej Karpathy TinyStories 15M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2408.1 [低][カタログ] `stories15M` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2408.1.1 [低][検証] `stories15M` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2408.1.2 [低][ライセンス] `stories15M` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2408.2 [低][カタログ] `stories15M` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2408.2.1 [低][Python] `stories15M` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2408.2.2 [低][UI] `stories15M` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2408.3 [低][検証] `stories15M` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2408.3.1 [低][テスト] `stories15M` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2408.3.2 [低][CI] `stories15M` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2409 [低][カタログ][検証] カタログモデル `stories42M`（Andrej Karpathy TinyStories 42M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2409.1 [低][カタログ] `stories42M` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2409.1.1 [低][検証] `stories42M` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2409.1.2 [低][ライセンス] `stories42M` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2409.2 [低][カタログ] `stories42M` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2409.2.1 [低][Python] `stories42M` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2409.2.2 [低][UI] `stories42M` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2409.3 [低][検証] `stories42M` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2409.3.1 [低][テスト] `stories42M` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2409.3.2 [低][CI] `stories42M` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2410 [低][カタログ][検証] カタログモデル `tiny-lm-f16`（SB Intuitions tiny-lm 29M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2410.1 [低][カタログ] `tiny-lm-f16` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2410.1.1 [低][検証] `tiny-lm-f16` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2410.1.2 [低][ライセンス] `tiny-lm-f16` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2410.2 [低][カタログ] `tiny-lm-f16` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2410.2.1 [低][Python] `tiny-lm-f16` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2410.2.2 [低][UI] `tiny-lm-f16` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2410.3 [低][検証] `tiny-lm-f16` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2410.3.1 [低][テスト] `tiny-lm-f16` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2410.3.2 [低][CI] `tiny-lm-f16` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2411 [低][カタログ][検証] カタログモデル `llm-jp-3-150m-f16`（llm-jp-3 150M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2411.1 [低][カタログ] `llm-jp-3-150m-f16` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2411.1.1 [低][検証] `llm-jp-3-150m-f16` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2411.1.2 [低][ライセンス] `llm-jp-3-150m-f16` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2411.2 [低][カタログ] `llm-jp-3-150m-f16` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2411.2.1 [低][Python] `llm-jp-3-150m-f16` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2411.2.2 [低][UI] `llm-jp-3-150m-f16` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2411.3 [低][検証] `llm-jp-3-150m-f16` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2411.3.1 [低][テスト] `llm-jp-3-150m-f16` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2411.3.2 [低][CI] `llm-jp-3-150m-f16` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2412 [低][カタログ][検証] カタログモデル `stories15M-f32`（Andrej Karpathy TinyStories 15M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2412.1 [低][カタログ] `stories15M-f32` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2412.1.1 [低][検証] `stories15M-f32` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2412.1.2 [低][ライセンス] `stories15M-f32` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2412.2 [低][カタログ] `stories15M-f32` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2412.2.1 [低][Python] `stories15M-f32` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2412.2.2 [低][UI] `stories15M-f32` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2412.3 [低][検証] `stories15M-f32` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2412.3.1 [低][テスト] `stories15M-f32` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2412.3.2 [低][CI] `stories15M-f32` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2413 [低][カタログ][検証] カタログモデル `stories42M-f32`（Andrej Karpathy TinyStories 42M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2413.1 [低][カタログ] `stories42M-f32` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2413.1.1 [低][検証] `stories42M-f32` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2413.1.2 [低][ライセンス] `stories42M-f32` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2413.2 [低][カタログ] `stories42M-f32` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2413.2.1 [低][Python] `stories42M-f32` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2413.2.2 [低][UI] `stories42M-f32` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2413.3 [低][検証] `stories42M-f32` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2413.3.1 [低][テスト] `stories42M-f32` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2413.3.2 [低][CI] `stories42M-f32` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2414 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-xsmall`（rinna japanese-gpt2 xsmall）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2414.1 [低][カタログ] `hf-japanese-gpt2-xsmall` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2414.1.1 [低][検証] `hf-japanese-gpt2-xsmall` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2414.1.2 [低][ライセンス] `hf-japanese-gpt2-xsmall` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2414.2 [低][カタログ] `hf-japanese-gpt2-xsmall` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2414.2.1 [低][Python] `hf-japanese-gpt2-xsmall` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2414.2.2 [低][UI] `hf-japanese-gpt2-xsmall` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2414.3 [低][検証] `hf-japanese-gpt2-xsmall` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2414.3.1 [低][テスト] `hf-japanese-gpt2-xsmall` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2414.3.2 [低][CI] `hf-japanese-gpt2-xsmall` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2415 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-small`（rinna japanese-gpt2 small）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2415.1 [低][カタログ] `hf-japanese-gpt2-small` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2415.1.1 [低][検証] `hf-japanese-gpt2-small` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2415.1.2 [低][ライセンス] `hf-japanese-gpt2-small` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2415.2 [低][カタログ] `hf-japanese-gpt2-small` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2415.2.1 [低][Python] `hf-japanese-gpt2-small` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2415.2.2 [低][UI] `hf-japanese-gpt2-small` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2415.3 [低][検証] `hf-japanese-gpt2-small` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2415.3.1 [低][テスト] `hf-japanese-gpt2-small` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2415.3.2 [低][CI] `hf-japanese-gpt2-small` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2416 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-150m-instruct3`（llm-jp-3 150M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2416.1 [低][カタログ] `hf-llm-jp-3-150m-instruct3` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2416.1.1 [低][検証] `hf-llm-jp-3-150m-instruct3` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2416.1.2 [低][ライセンス] `hf-llm-jp-3-150m-instruct3` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2416.2 [低][カタログ] `hf-llm-jp-3-150m-instruct3` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2416.2.1 [低][Python] `hf-llm-jp-3-150m-instruct3` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2416.2.2 [低][UI] `hf-llm-jp-3-150m-instruct3` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2416.3 [低][検証] `hf-llm-jp-3-150m-instruct3` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2416.3.1 [低][テスト] `hf-llm-jp-3-150m-instruct3` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2416.3.2 [低][CI] `hf-llm-jp-3-150m-instruct3` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2417 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-neox-small`（rinna japanese-gpt-neox small）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2417.1 [低][カタログ] `hf-japanese-gpt-neox-small` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2417.1.1 [低][検証] `hf-japanese-gpt-neox-small` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2417.1.2 [低][ライセンス] `hf-japanese-gpt-neox-small` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2417.2 [低][カタログ] `hf-japanese-gpt-neox-small` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2417.2.1 [低][Python] `hf-japanese-gpt-neox-small` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2417.2.2 [低][UI] `hf-japanese-gpt-neox-small` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2417.3 [低][検証] `hf-japanese-gpt-neox-small` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2417.3.1 [低][テスト] `hf-japanese-gpt-neox-small` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2417.3.2 [低][CI] `hf-japanese-gpt-neox-small` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2418 [低][カタログ][検証] カタログモデル `hf-lfm2.5-230m`（Liquid AI LFM2.5 230M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2418.1 [低][カタログ] `hf-lfm2.5-230m` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2418.1.1 [低][検証] `hf-lfm2.5-230m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2418.1.2 [低][ライセンス] `hf-lfm2.5-230m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2418.2 [低][カタログ] `hf-lfm2.5-230m` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2418.2.1 [低][Python] `hf-lfm2.5-230m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2418.2.2 [低][UI] `hf-lfm2.5-230m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2418.3 [低][検証] `hf-lfm2.5-230m` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2418.3.1 [低][テスト] `hf-lfm2.5-230m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2418.3.2 [低][CI] `hf-lfm2.5-230m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2419 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1c-lfm2-350m-q4`（Shisa V2.1c LFM2 350M (4-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2419.1 [低][カタログ] `hf-shisa-v2.1c-lfm2-350m-q4` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2419.1.1 [低][検証] `hf-shisa-v2.1c-lfm2-350m-q4` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2419.1.2 [低][ライセンス] `hf-shisa-v2.1c-lfm2-350m-q4` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2419.2 [低][カタログ] `hf-shisa-v2.1c-lfm2-350m-q4` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2419.2.1 [低][Python] `hf-shisa-v2.1c-lfm2-350m-q4` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2419.2.2 [低][UI] `hf-shisa-v2.1c-lfm2-350m-q4` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2419.3 [低][検証] `hf-shisa-v2.1c-lfm2-350m-q4` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2419.3.1 [低][テスト] `hf-shisa-v2.1c-lfm2-350m-q4` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2419.3.2 [低][CI] `hf-shisa-v2.1c-lfm2-350m-q4` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2420 [低][カタログ][検証] カタログモデル `hf-gemma-3-270m`（Google Gemma 3 270M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2420.1 [低][カタログ] `hf-gemma-3-270m` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2420.1.1 [低][検証] `hf-gemma-3-270m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2420.1.2 [低][ライセンス] `hf-gemma-3-270m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2420.2 [低][カタログ] `hf-gemma-3-270m` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2420.2.1 [低][Python] `hf-gemma-3-270m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2420.2.2 [低][UI] `hf-gemma-3-270m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2420.3 [低][検証] `hf-gemma-3-270m` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2420.3.1 [低][テスト] `hf-gemma-3-270m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2420.3.2 [低][CI] `hf-gemma-3-270m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2421 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-medium`（rinna japanese-gpt2 medium）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2421.1 [低][カタログ] `hf-japanese-gpt2-medium` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2421.1.1 [低][検証] `hf-japanese-gpt2-medium` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2421.1.2 [低][ライセンス] `hf-japanese-gpt2-medium` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2421.2 [低][カタログ] `hf-japanese-gpt2-medium` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2421.2.1 [低][Python] `hf-japanese-gpt2-medium` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2421.2.2 [低][UI] `hf-japanese-gpt2-medium` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2421.3 [低][検証] `hf-japanese-gpt2-medium` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2421.3.1 [低][テスト] `hf-japanese-gpt2-medium` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2421.3.2 [低][CI] `hf-japanese-gpt2-medium` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2422 [低][カタログ][検証] カタログモデル `hf-lfm2.5-350m`（Liquid AI LFM2.5 350M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2422.1 [低][カタログ] `hf-lfm2.5-350m` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2422.1.1 [低][検証] `hf-lfm2.5-350m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2422.1.2 [低][ライセンス] `hf-lfm2.5-350m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2422.2 [低][カタログ] `hf-lfm2.5-350m` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2422.2.1 [低][Python] `hf-lfm2.5-350m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2422.2.2 [低][UI] `hf-lfm2.5-350m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2422.3 [低][検証] `hf-lfm2.5-350m` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2422.3.1 [低][テスト] `hf-lfm2.5-350m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2422.3.2 [低][CI] `hf-lfm2.5-350m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2423 [低][カタログ][検証] カタログモデル `hf-lfm2-350m-enjp-mt-to-japanese`（Liquid AI LFM2 350M ENJP-MT (English → Japanese)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2423.1 [低][カタログ] `hf-lfm2-350m-enjp-mt-to-japanese` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2423.1.1 [低][検証] `hf-lfm2-350m-enjp-mt-to-japanese` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2423.1.2 [低][ライセンス] `hf-lfm2-350m-enjp-mt-to-japanese` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2423.2 [低][カタログ] `hf-lfm2-350m-enjp-mt-to-japanese` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2423.2.1 [低][Python] `hf-lfm2-350m-enjp-mt-to-japanese` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2423.2.2 [低][UI] `hf-lfm2-350m-enjp-mt-to-japanese` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2423.3 [低][検証] `hf-lfm2-350m-enjp-mt-to-japanese` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2423.3.1 [低][テスト] `hf-lfm2-350m-enjp-mt-to-japanese` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2423.3.2 [低][CI] `hf-lfm2-350m-enjp-mt-to-japanese` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2424 [低][カタログ][検証] カタログモデル `hf-lfm2-350m-enjp-mt-to-english`（Liquid AI LFM2 350M ENJP-MT (Japanese → English)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2424.1 [低][カタログ] `hf-lfm2-350m-enjp-mt-to-english` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2424.1.1 [低][検証] `hf-lfm2-350m-enjp-mt-to-english` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2424.1.2 [低][ライセンス] `hf-lfm2-350m-enjp-mt-to-english` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2424.2 [低][カタログ] `hf-lfm2-350m-enjp-mt-to-english` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2424.2.1 [低][Python] `hf-lfm2-350m-enjp-mt-to-english` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2424.2.2 [低][UI] `hf-lfm2-350m-enjp-mt-to-english` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2424.3 [低][検証] `hf-lfm2-350m-enjp-mt-to-english` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2424.3.1 [低][テスト] `hf-lfm2-350m-enjp-mt-to-english` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2424.3.2 [低][CI] `hf-lfm2-350m-enjp-mt-to-english` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2425 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1c-lfm2-350m`（Shisa V2.1c LFM2 350M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2425.1 [低][カタログ] `hf-shisa-v2.1c-lfm2-350m` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2425.1.1 [低][検証] `hf-shisa-v2.1c-lfm2-350m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2425.1.2 [低][ライセンス] `hf-shisa-v2.1c-lfm2-350m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2425.2 [低][カタログ] `hf-shisa-v2.1c-lfm2-350m` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2425.2.1 [低][Python] `hf-shisa-v2.1c-lfm2-350m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2425.2.2 [低][UI] `hf-shisa-v2.1c-lfm2-350m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2425.3 [低][検証] `hf-shisa-v2.1c-lfm2-350m` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2425.3.1 [低][テスト] `hf-shisa-v2.1c-lfm2-350m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2425.3.2 [低][CI] `hf-shisa-v2.1c-lfm2-350m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2426 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-1.7b`（Prism ML Ternary Bonsai 1.7B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2426.1 [低][カタログ] `hf-ternary-bonsai-1.7b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2426.1.1 [低][検証] `hf-ternary-bonsai-1.7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2426.1.2 [低][ライセンス] `hf-ternary-bonsai-1.7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2426.2 [低][カタログ] `hf-ternary-bonsai-1.7b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2426.2.1 [低][Python] `hf-ternary-bonsai-1.7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2426.2.2 [低][UI] `hf-ternary-bonsai-1.7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2426.3 [低][検証] `hf-ternary-bonsai-1.7b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2426.3.1 [低][テスト] `hf-ternary-bonsai-1.7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2426.3.2 [低][CI] `hf-ternary-bonsai-1.7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2427 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-440m`（llm-jp-3 440M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2427.1 [低][カタログ] `hf-llm-jp-3-440m` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2427.1.1 [低][検証] `hf-llm-jp-3-440m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2427.1.2 [低][ライセンス] `hf-llm-jp-3-440m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2427.2 [低][カタログ] `hf-llm-jp-3-440m` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2427.2.1 [低][Python] `hf-llm-jp-3-440m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2427.2.2 [低][UI] `hf-llm-jp-3-440m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2427.3 [低][検証] `hf-llm-jp-3-440m` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2427.3.1 [低][テスト] `hf-llm-jp-3-440m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2427.3.2 [低][CI] `hf-llm-jp-3-440m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2428 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-440m-instruct3`（llm-jp-3 440M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2428.1 [低][カタログ] `hf-llm-jp-3-440m-instruct3` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2428.1.1 [低][検証] `hf-llm-jp-3-440m-instruct3` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2428.1.2 [低][ライセンス] `hf-llm-jp-3-440m-instruct3` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2428.2 [低][カタログ] `hf-llm-jp-3-440m-instruct3` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2428.2.1 [低][Python] `hf-llm-jp-3-440m-instruct3` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2428.2.2 [低][UI] `hf-llm-jp-3-440m-instruct3` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2428.3 [低][検証] `hf-llm-jp-3-440m-instruct3` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2428.3.1 [低][テスト] `hf-llm-jp-3-440m-instruct3` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2428.3.2 [低][CI] `hf-llm-jp-3-440m-instruct3` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2429 [低][カタログ][検証] カタログモデル `hf-qwen2.5-0.5b-instruct`（Alibaba Qwen2.5 0.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2429.1 [低][カタログ] `hf-qwen2.5-0.5b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2429.1.1 [低][検証] `hf-qwen2.5-0.5b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2429.1.2 [低][ライセンス] `hf-qwen2.5-0.5b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2429.2 [低][カタログ] `hf-qwen2.5-0.5b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2429.2.1 [低][Python] `hf-qwen2.5-0.5b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2429.2.2 [低][UI] `hf-qwen2.5-0.5b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2429.3 [低][検証] `hf-qwen2.5-0.5b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2429.3.1 [低][テスト] `hf-qwen2.5-0.5b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2429.3.2 [低][CI] `hf-qwen2.5-0.5b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2430 [低][カタログ][検証] カタログモデル `hf-bonsai-4b`（Prism ML Bonsai 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2430.1 [低][カタログ] `hf-bonsai-4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2430.1.1 [低][検証] `hf-bonsai-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2430.1.2 [低][ライセンス] `hf-bonsai-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2430.2 [低][カタログ] `hf-bonsai-4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2430.2.1 [低][Python] `hf-bonsai-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2430.2.2 [低][UI] `hf-bonsai-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2430.3 [低][検証] `hf-bonsai-4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2430.3.1 [低][テスト] `hf-bonsai-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2430.3.2 [低][CI] `hf-bonsai-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2431 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-0.8b-q2`（PFN PLaMo 3 Translate 0.8B (2-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2431.1 [低][カタログ] `hf-plamo-3-translate-0.8b-q2` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2431.1.1 [低][検証] `hf-plamo-3-translate-0.8b-q2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2431.1.2 [低][ライセンス] `hf-plamo-3-translate-0.8b-q2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2431.2 [低][カタログ] `hf-plamo-3-translate-0.8b-q2` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2431.2.1 [低][Python] `hf-plamo-3-translate-0.8b-q2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2431.2.2 [低][UI] `hf-plamo-3-translate-0.8b-q2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2431.3 [低][検証] `hf-plamo-3-translate-0.8b-q2` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2431.3.1 [低][テスト] `hf-plamo-3-translate-0.8b-q2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2431.3.2 [低][CI] `hf-plamo-3-translate-0.8b-q2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2432 [低][カタログ][検証] カタログモデル `hf-qwen3-0.6b-thinking`（Alibaba Qwen3 0.6B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2432.1 [低][カタログ] `hf-qwen3-0.6b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2432.1.1 [低][検証] `hf-qwen3-0.6b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2432.1.2 [低][ライセンス] `hf-qwen3-0.6b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2432.2 [低][カタログ] `hf-qwen3-0.6b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2432.2.1 [低][Python] `hf-qwen3-0.6b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2432.2.2 [低][UI] `hf-qwen3-0.6b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2432.3 [低][検証] `hf-qwen3-0.6b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2432.3.1 [低][テスト] `hf-qwen3-0.6b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2432.3.2 [低][CI] `hf-qwen3-0.6b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2433 [低][カタログ][検証] カタログモデル `hf-qwen3-0.6b`（Alibaba Qwen3 0.6B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2433.1 [低][カタログ] `hf-qwen3-0.6b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2433.1.1 [低][検証] `hf-qwen3-0.6b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2433.1.2 [低][ライセンス] `hf-qwen3-0.6b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2433.2 [低][カタログ] `hf-qwen3-0.6b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2433.2.1 [低][Python] `hf-qwen3-0.6b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2433.2.2 [低][UI] `hf-qwen3-0.6b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2433.3 [低][検証] `hf-qwen3-0.6b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2433.3.1 [低][テスト] `hf-qwen3-0.6b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2433.3.2 [低][CI] `hf-qwen3-0.6b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2434 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-0.8b`（PFN PLaMo 3 Translate 0.8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2434.1 [低][カタログ] `hf-plamo-3-translate-0.8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2434.1.1 [低][検証] `hf-plamo-3-translate-0.8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2434.1.2 [低][ライセンス] `hf-plamo-3-translate-0.8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2434.2 [低][カタログ] `hf-plamo-3-translate-0.8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2434.2.1 [低][Python] `hf-plamo-3-translate-0.8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2434.2.2 [低][UI] `hf-plamo-3-translate-0.8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2434.3 [低][検証] `hf-plamo-3-translate-0.8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2434.3.1 [低][テスト] `hf-plamo-3-translate-0.8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2434.3.2 [低][CI] `hf-plamo-3-translate-0.8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2435 [低][カタログ][検証] カタログモデル `hf-lfm2-700m`（Liquid AI LFM2 700M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2435.1 [低][カタログ] `hf-lfm2-700m` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2435.1.1 [低][検証] `hf-lfm2-700m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2435.1.2 [低][ライセンス] `hf-lfm2-700m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2435.2 [低][カタログ] `hf-lfm2-700m` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2435.2.1 [低][Python] `hf-lfm2-700m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2435.2.2 [低][UI] `hf-lfm2-700m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2435.3 [低][検証] `hf-lfm2-700m` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2435.3.1 [低][テスト] `hf-lfm2-700m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2435.3.2 [低][CI] `hf-lfm2-700m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2436 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-thinking`（Alibaba Qwen3.5 0.8B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2436.1 [低][カタログ] `hf-qwen3.5-0.8b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2436.1.1 [低][検証] `hf-qwen3.5-0.8b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2436.1.2 [低][ライセンス] `hf-qwen3.5-0.8b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2436.2 [低][カタログ] `hf-qwen3.5-0.8b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2436.2.1 [低][Python] `hf-qwen3.5-0.8b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2436.2.2 [低][UI] `hf-qwen3.5-0.8b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2436.3 [低][検証] `hf-qwen3.5-0.8b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2436.3.1 [低][テスト] `hf-qwen3.5-0.8b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2436.3.2 [低][CI] `hf-qwen3.5-0.8b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2437 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b`（Alibaba Qwen3.5 0.8B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2437.1 [低][カタログ] `hf-qwen3.5-0.8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2437.1.1 [低][検証] `hf-qwen3.5-0.8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2437.1.2 [低][ライセンス] `hf-qwen3.5-0.8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2437.2 [低][カタログ] `hf-qwen3.5-0.8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2437.2.1 [低][Python] `hf-qwen3.5-0.8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2437.2.2 [低][UI] `hf-qwen3.5-0.8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2437.3 [低][検証] `hf-qwen3.5-0.8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2437.3.1 [低][テスト] `hf-qwen3.5-0.8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2437.3.2 [低][CI] `hf-qwen3.5-0.8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2438 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking`（Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2438.1 [低][カタログ] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2438.1.1 [低][検証] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2438.1.2 [低][ライセンス] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2438.2 [低][カタログ] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2438.2.1 [低][Python] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2438.2.2 [低][UI] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2438.3 [低][検証] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2438.3.1 [低][テスト] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2438.3.2 [低][CI] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2439 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-japanese-sft-v2.5`（Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2439.1 [低][カタログ] `hf-qwen3.5-0.8b-japanese-sft-v2.5` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2439.1.1 [低][検証] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2439.1.2 [低][ライセンス] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2439.2 [低][カタログ] `hf-qwen3.5-0.8b-japanese-sft-v2.5` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2439.2.1 [低][Python] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2439.2.2 [低][UI] `hf-qwen3.5-0.8b-japanese-sft-v2.5` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2439.3 [低][検証] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2439.3.1 [低][テスト] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2439.3.2 [低][CI] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2440 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-0.5b`（SB Intuitions sarashina2.2 0.5B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2440.1 [低][カタログ] `hf-sarashina2.2-0.5b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2440.1.1 [低][検証] `hf-sarashina2.2-0.5b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2440.1.2 [低][ライセンス] `hf-sarashina2.2-0.5b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2440.2 [低][カタログ] `hf-sarashina2.2-0.5b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2440.2.1 [低][Python] `hf-sarashina2.2-0.5b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2440.2.2 [低][UI] `hf-sarashina2.2-0.5b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2440.3 [低][検証] `hf-sarashina2.2-0.5b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2440.3.1 [低][テスト] `hf-sarashina2.2-0.5b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2440.3.2 [低][CI] `hf-sarashina2.2-0.5b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2441 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-0.5b-instruct`（SB Intuitions sarashina2.2 0.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2441.1 [低][カタログ] `hf-sarashina2.2-0.5b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2441.1.1 [低][検証] `hf-sarashina2.2-0.5b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2441.1.2 [低][ライセンス] `hf-sarashina2.2-0.5b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2441.2 [低][カタログ] `hf-sarashina2.2-0.5b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2441.2.1 [低][Python] `hf-sarashina2.2-0.5b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2441.2.2 [低][UI] `hf-sarashina2.2-0.5b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2441.3 [低][検証] `hf-sarashina2.2-0.5b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2441.3.1 [低][テスト] `hf-sarashina2.2-0.5b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2441.3.2 [低][CI] `hf-sarashina2.2-0.5b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2442 [低][カタログ][検証] カタログモデル `hf-cat-translate-0.8b`（CyberAgent CAT-Translate 0.8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2442.1 [低][カタログ] `hf-cat-translate-0.8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2442.1.1 [低][検証] `hf-cat-translate-0.8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2442.1.2 [低][ライセンス] `hf-cat-translate-0.8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2442.2 [低][カタログ] `hf-cat-translate-0.8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2442.2.1 [低][Python] `hf-cat-translate-0.8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2442.2.2 [低][UI] `hf-cat-translate-0.8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2442.3 [低][検証] `hf-cat-translate-0.8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2442.3.1 [低][テスト] `hf-cat-translate-0.8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2442.3.2 [低][CI] `hf-cat-translate-0.8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2443 [低][カタログ][検証] カタログモデル `hf-plamo-3-610m-fin-instruct`（PFN PLaMo 3 610M Fin Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2443.1 [低][カタログ] `hf-plamo-3-610m-fin-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2443.1.1 [低][検証] `hf-plamo-3-610m-fin-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2443.1.2 [低][ライセンス] `hf-plamo-3-610m-fin-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2443.2 [低][カタログ] `hf-plamo-3-610m-fin-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2443.2.1 [低][Python] `hf-plamo-3-610m-fin-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2443.2.2 [低][UI] `hf-plamo-3-610m-fin-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2443.3 [低][検証] `hf-plamo-3-610m-fin-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2443.3.1 [低][テスト] `hf-plamo-3-610m-fin-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2443.3.2 [低][CI] `hf-plamo-3-610m-fin-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2444 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-980m-instruct3`（llm-jp-3 980M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2444.1 [低][カタログ] `hf-llm-jp-3-980m-instruct3` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2444.1.1 [低][検証] `hf-llm-jp-3-980m-instruct3` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2444.1.2 [低][ライセンス] `hf-llm-jp-3-980m-instruct3` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2444.2 [低][カタログ] `hf-llm-jp-3-980m-instruct3` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2444.2.1 [低][Python] `hf-llm-jp-3-980m-instruct3` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2444.2.2 [低][UI] `hf-llm-jp-3-980m-instruct3` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2444.3 [低][検証] `hf-llm-jp-3-980m-instruct3` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2444.3.1 [低][テスト] `hf-llm-jp-3-980m-instruct3` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2444.3.2 [低][CI] `hf-llm-jp-3-980m-instruct3` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2445 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-4b`（Prism ML Ternary Bonsai 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2445.1 [低][カタログ] `hf-ternary-bonsai-4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2445.1.1 [低][検証] `hf-ternary-bonsai-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2445.1.2 [低][ライセンス] `hf-ternary-bonsai-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2445.2 [低][カタログ] `hf-ternary-bonsai-4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2445.2.1 [低][Python] `hf-ternary-bonsai-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2445.2.2 [低][UI] `hf-ternary-bonsai-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2445.3 [低][検証] `hf-ternary-bonsai-4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2445.3.1 [低][テスト] `hf-ternary-bonsai-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2445.3.2 [低][CI] `hf-ternary-bonsai-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2446 [低][カタログ][検証] カタログモデル `hf-gemma-3-1b`（Google Gemma 3 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2446.1 [低][カタログ] `hf-gemma-3-1b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2446.1.1 [低][検証] `hf-gemma-3-1b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2446.1.2 [低][ライセンス] `hf-gemma-3-1b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2446.2 [低][カタログ] `hf-gemma-3-1b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2446.2.1 [低][Python] `hf-gemma-3-1b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2446.2.2 [低][UI] `hf-gemma-3-1b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2446.3 [低][検証] `hf-gemma-3-1b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2446.3.1 [低][テスト] `hf-gemma-3-1b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2446.3.2 [低][CI] `hf-gemma-3-1b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2447 [低][カタログ][検証] カタログモデル `hf-bonsai-8b`（Prism ML Bonsai 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2447.1 [低][カタログ] `hf-bonsai-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2447.1.1 [低][検証] `hf-bonsai-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2447.1.2 [低][ライセンス] `hf-bonsai-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2447.2 [低][カタログ] `hf-bonsai-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2447.2.1 [低][Python] `hf-bonsai-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2447.2.2 [低][UI] `hf-bonsai-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2447.3 [低][検証] `hf-bonsai-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2447.3.1 [低][テスト] `hf-bonsai-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2447.3.2 [低][CI] `hf-bonsai-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2448 [低][カタログ][検証] カタログモデル `hf-lfm2.5-1.2b-instruct`（Liquid AI LFM2.5 1.2B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2448.1 [低][カタログ] `hf-lfm2.5-1.2b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2448.1.1 [低][検証] `hf-lfm2.5-1.2b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2448.1.2 [低][ライセンス] `hf-lfm2.5-1.2b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2448.2 [低][カタログ] `hf-lfm2.5-1.2b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2448.2.1 [低][Python] `hf-lfm2.5-1.2b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2448.2.2 [低][UI] `hf-lfm2.5-1.2b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2448.3 [低][検証] `hf-lfm2.5-1.2b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2448.3.1 [低][テスト] `hf-lfm2.5-1.2b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2448.3.2 [低][CI] `hf-lfm2.5-1.2b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2449 [低][カタログ][検証] カタログモデル `hf-lfm2.5-1.2b-jp`（Liquid AI LFM2.5 1.2B JP）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2449.1 [低][カタログ] `hf-lfm2.5-1.2b-jp` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2449.1.1 [低][検証] `hf-lfm2.5-1.2b-jp` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2449.1.2 [低][ライセンス] `hf-lfm2.5-1.2b-jp` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2449.2 [低][カタログ] `hf-lfm2.5-1.2b-jp` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2449.2.1 [低][Python] `hf-lfm2.5-1.2b-jp` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2449.2.2 [低][UI] `hf-lfm2.5-1.2b-jp` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2449.3 [低][検証] `hf-lfm2.5-1.2b-jp` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2449.3.1 [低][テスト] `hf-lfm2.5-1.2b-jp` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2449.3.2 [低][CI] `hf-lfm2.5-1.2b-jp` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2450 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-lfm2-1.2b`（Shisa V2.1 LFM2 1.2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2450.1 [低][カタログ] `hf-shisa-v2.1-lfm2-1.2b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2450.1.1 [低][検証] `hf-shisa-v2.1-lfm2-1.2b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2450.1.2 [低][ライセンス] `hf-shisa-v2.1-lfm2-1.2b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2450.2 [低][カタログ] `hf-shisa-v2.1-lfm2-1.2b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2450.2.1 [低][Python] `hf-shisa-v2.1-lfm2-1.2b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2450.2.2 [低][UI] `hf-shisa-v2.1-lfm2-1.2b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2450.3 [低][検証] `hf-shisa-v2.1-lfm2-1.2b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2450.3.1 [低][テスト] `hf-shisa-v2.1-lfm2-1.2b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2450.3.2 [低][CI] `hf-shisa-v2.1-lfm2-1.2b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2451 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-1b`（rinna japanese-gpt 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2451.1 [低][カタログ] `hf-japanese-gpt-1b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2451.1.1 [低][検証] `hf-japanese-gpt-1b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2451.1.2 [低][ライセンス] `hf-japanese-gpt-1b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2451.2 [低][カタログ] `hf-japanese-gpt-1b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2451.2.1 [低][Python] `hf-japanese-gpt-1b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2451.2.2 [低][UI] `hf-japanese-gpt-1b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2451.3 [低][検証] `hf-japanese-gpt-1b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2451.3.1 [低][テスト] `hf-japanese-gpt-1b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2451.3.2 [低][CI] `hf-japanese-gpt-1b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2452 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-1b-instruct`（SB Intuitions sarashina2.2 1B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2452.1 [低][カタログ] `hf-sarashina2.2-1b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2452.1.1 [低][検証] `hf-sarashina2.2-1b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2452.1.2 [低][ライセンス] `hf-sarashina2.2-1b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2452.2 [低][カタログ] `hf-sarashina2.2-1b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2452.2.1 [低][Python] `hf-sarashina2.2-1b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2452.2.2 [低][UI] `hf-sarashina2.2-1b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2452.3 [低][検証] `hf-sarashina2.2-1b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2452.3.1 [低][テスト] `hf-sarashina2.2-1b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2452.3.2 [低][CI] `hf-sarashina2.2-1b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2453 [低][カタログ][検証] カタログモデル `hf-cat-translate-1.4b`（CyberAgent CAT-Translate 1.4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2453.1 [低][カタログ] `hf-cat-translate-1.4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2453.1.1 [低][検証] `hf-cat-translate-1.4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2453.1.2 [低][ライセンス] `hf-cat-translate-1.4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2453.2 [低][カタログ] `hf-cat-translate-1.4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2453.2.1 [低][Python] `hf-cat-translate-1.4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2453.2.2 [低][UI] `hf-cat-translate-1.4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2453.3 [低][検証] `hf-cat-translate-1.4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2453.3.1 [低][テスト] `hf-cat-translate-1.4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2453.3.2 [低][CI] `hf-cat-translate-1.4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2454 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-1b`（SB Intuitions sarashina2.2 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2454.1 [低][カタログ] `hf-sarashina2.2-1b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2454.1.1 [低][検証] `hf-sarashina2.2-1b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2454.1.2 [低][ライセンス] `hf-sarashina2.2-1b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2454.2 [低][カタログ] `hf-sarashina2.2-1b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2454.2.1 [低][Python] `hf-sarashina2.2-1b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2454.2.2 [低][UI] `hf-sarashina2.2-1b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2454.3 [低][検証] `hf-sarashina2.2-1b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2454.3.1 [低][テスト] `hf-sarashina2.2-1b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2454.3.2 [低][CI] `hf-sarashina2.2-1b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2455 [低][カタログ][検証] カタログモデル `hf-sarashina2.1-1b`（SB Intuitions sarashina2.1 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2455.1 [低][カタログ] `hf-sarashina2.1-1b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2455.1.1 [低][検証] `hf-sarashina2.1-1b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2455.1.2 [低][ライセンス] `hf-sarashina2.1-1b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2455.2 [低][カタログ] `hf-sarashina2.1-1b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2455.2.1 [低][Python] `hf-sarashina2.1-1b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2455.2.2 [低][UI] `hf-sarashina2.1-1b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2455.3 [低][検証] `hf-sarashina2.1-1b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2455.3.1 [低][テスト] `hf-sarashina2.1-1b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2455.3.2 [低][CI] `hf-sarashina2.1-1b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2456 [低][カタログ][検証] カタログモデル `hf-gpt-neox-japanese-1.4b`（Stockmark gpt-neox-japanese 1.4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2456.1 [低][カタログ] `hf-gpt-neox-japanese-1.4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2456.1.1 [低][検証] `hf-gpt-neox-japanese-1.4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2456.1.2 [低][ライセンス] `hf-gpt-neox-japanese-1.4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2456.2 [低][カタログ] `hf-gpt-neox-japanese-1.4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2456.2.1 [低][Python] `hf-gpt-neox-japanese-1.4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2456.2.2 [低][UI] `hf-gpt-neox-japanese-1.4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2456.3 [低][検証] `hf-gpt-neox-japanese-1.4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2456.3.1 [低][テスト] `hf-gpt-neox-japanese-1.4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2456.3.2 [低][CI] `hf-gpt-neox-japanese-1.4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2457 [低][カタログ][検証] カタログモデル `hf-tinyswallow-1.5b-instruct`（Sakana AI TinySwallow 1.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2457.1 [低][カタログ] `hf-tinyswallow-1.5b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2457.1.1 [低][検証] `hf-tinyswallow-1.5b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2457.1.2 [低][ライセンス] `hf-tinyswallow-1.5b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2457.2 [低][カタログ] `hf-tinyswallow-1.5b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2457.2.1 [低][Python] `hf-tinyswallow-1.5b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2457.2.2 [低][UI] `hf-tinyswallow-1.5b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2457.3 [低][検証] `hf-tinyswallow-1.5b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2457.3.1 [低][テスト] `hf-tinyswallow-1.5b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2457.3.2 [低][CI] `hf-tinyswallow-1.5b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2458 [低][カタログ][検証] カタログモデル `hf-rakutenai-2.0-mini`（RakutenAI 2.0 mini）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2458.1 [低][カタログ] `hf-rakutenai-2.0-mini` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2458.1.1 [低][検証] `hf-rakutenai-2.0-mini` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2458.1.2 [低][ライセンス] `hf-rakutenai-2.0-mini` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2458.2 [低][カタログ] `hf-rakutenai-2.0-mini` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2458.2.1 [低][Python] `hf-rakutenai-2.0-mini` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2458.2.2 [低][UI] `hf-rakutenai-2.0-mini` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2458.3 [低][検証] `hf-rakutenai-2.0-mini` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2458.3.1 [低][テスト] `hf-rakutenai-2.0-mini` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2458.3.2 [低][CI] `hf-rakutenai-2.0-mini` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2459 [低][カタログ][検証] カタログモデル `hf-rakutenai-2.0-mini-instruct`（RakutenAI 2.0 mini instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2459.1 [低][カタログ] `hf-rakutenai-2.0-mini-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2459.1.1 [低][検証] `hf-rakutenai-2.0-mini-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2459.1.2 [低][ライセンス] `hf-rakutenai-2.0-mini-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2459.2 [低][カタログ] `hf-rakutenai-2.0-mini-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2459.2.1 [低][Python] `hf-rakutenai-2.0-mini-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2459.2.2 [低][UI] `hf-rakutenai-2.0-mini-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2459.3 [低][検証] `hf-rakutenai-2.0-mini-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2459.3.1 [低][テスト] `hf-rakutenai-2.0-mini-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2459.3.2 [低][CI] `hf-rakutenai-2.0-mini-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2460 [低][カタログ][検証] カタログモデル `hf-tinyswallow-1.5b`（Sakana AI TinySwallow 1.5B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2460.1 [低][カタログ] `hf-tinyswallow-1.5b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2460.1.1 [低][検証] `hf-tinyswallow-1.5b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2460.1.2 [低][ライセンス] `hf-tinyswallow-1.5b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2460.2 [低][カタログ] `hf-tinyswallow-1.5b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2460.2.1 [低][Python] `hf-tinyswallow-1.5b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2460.2.2 [低][UI] `hf-tinyswallow-1.5b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2460.3 [低][検証] `hf-tinyswallow-1.5b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2460.3.1 [低][テスト] `hf-tinyswallow-1.5b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2460.3.2 [低][CI] `hf-tinyswallow-1.5b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2461 [低][カタログ][検証] カタログモデル `hf-qwen2.5-1.5b-instruct`（Alibaba Qwen2.5 1.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2461.1 [低][カタログ] `hf-qwen2.5-1.5b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2461.1.1 [低][検証] `hf-qwen2.5-1.5b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2461.1.2 [低][ライセンス] `hf-qwen2.5-1.5b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2461.2 [低][カタログ] `hf-qwen2.5-1.5b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2461.2.1 [低][Python] `hf-qwen2.5-1.5b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2461.2.2 [低][UI] `hf-qwen2.5-1.5b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2461.3 [低][検証] `hf-qwen2.5-1.5b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2461.3.1 [低][テスト] `hf-qwen2.5-1.5b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2461.3.2 [低][CI] `hf-qwen2.5-1.5b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2462 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-2b-q2`（PFN PLaMo 3 Translate 2B (2-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2462.1 [低][カタログ] `hf-plamo-3-translate-2b-q2` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2462.1.1 [低][検証] `hf-plamo-3-translate-2b-q2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2462.1.2 [低][ライセンス] `hf-plamo-3-translate-2b-q2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2462.2 [低][カタログ] `hf-plamo-3-translate-2b-q2` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2462.2.1 [低][Python] `hf-plamo-3-translate-2b-q2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2462.2.2 [低][UI] `hf-plamo-3-translate-2b-q2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2462.3 [低][検証] `hf-plamo-3-translate-2b-q2` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2462.3.1 [低][テスト] `hf-plamo-3-translate-2b-q2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2462.3.2 [低][CI] `hf-plamo-3-translate-2b-q2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2463 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-1.7b`（LINE japanese-large-lm 1.7B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2463.1 [低][カタログ] `hf-japanese-large-lm-1.7b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2463.1.1 [低][検証] `hf-japanese-large-lm-1.7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2463.1.2 [低][ライセンス] `hf-japanese-large-lm-1.7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2463.2 [低][カタログ] `hf-japanese-large-lm-1.7b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2463.2.1 [低][Python] `hf-japanese-large-lm-1.7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2463.2.2 [低][UI] `hf-japanese-large-lm-1.7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2463.3 [低][検証] `hf-japanese-large-lm-1.7b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2463.3.1 [低][テスト] `hf-japanese-large-lm-1.7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2463.3.2 [低][CI] `hf-japanese-large-lm-1.7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2464 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-1.7b-instruction-sft`（LINE japanese-large-lm 1.7B instruction-sft）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2464.1 [低][カタログ] `hf-japanese-large-lm-1.7b-instruction-sft` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2464.1.1 [低][検証] `hf-japanese-large-lm-1.7b-instruction-sft` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2464.1.2 [低][ライセンス] `hf-japanese-large-lm-1.7b-instruction-sft` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2464.2 [低][カタログ] `hf-japanese-large-lm-1.7b-instruction-sft` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2464.2.1 [低][Python] `hf-japanese-large-lm-1.7b-instruction-sft` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2464.2.2 [低][UI] `hf-japanese-large-lm-1.7b-instruction-sft` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2464.3 [低][検証] `hf-japanese-large-lm-1.7b-instruction-sft` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2464.3.1 [低][テスト] `hf-japanese-large-lm-1.7b-instruction-sft` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2464.3.2 [低][CI] `hf-japanese-large-lm-1.7b-instruction-sft` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2465 [低][カタログ][検証] カタログモデル `hf-eurollm-1.7b-instruct`（EuroLLM 1.7B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2465.1 [低][カタログ] `hf-eurollm-1.7b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2465.1.1 [低][検証] `hf-eurollm-1.7b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2465.1.2 [低][ライセンス] `hf-eurollm-1.7b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2465.2 [低][カタログ] `hf-eurollm-1.7b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2465.2.1 [低][Python] `hf-eurollm-1.7b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2465.2.2 [低][UI] `hf-eurollm-1.7b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2465.3 [低][検証] `hf-eurollm-1.7b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2465.3.1 [低][テスト] `hf-eurollm-1.7b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2465.3.2 [低][CI] `hf-eurollm-1.7b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2466 [低][カタログ][検証] カタログモデル `hf-qwen3-1.7b-thinking`（Alibaba Qwen3 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2466.1 [低][カタログ] `hf-qwen3-1.7b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2466.1.1 [低][検証] `hf-qwen3-1.7b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2466.1.2 [低][ライセンス] `hf-qwen3-1.7b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2466.2 [低][カタログ] `hf-qwen3-1.7b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2466.2.1 [低][Python] `hf-qwen3-1.7b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2466.2.2 [低][UI] `hf-qwen3-1.7b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2466.3 [低][検証] `hf-qwen3-1.7b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2466.3.1 [低][テスト] `hf-qwen3-1.7b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2466.3.2 [低][CI] `hf-qwen3-1.7b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2467 [低][カタログ][検証] カタログモデル `hf-qwen3-1.7b`（Alibaba Qwen3 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2467.1 [低][カタログ] `hf-qwen3-1.7b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2467.1.1 [低][検証] `hf-qwen3-1.7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2467.1.2 [低][ライセンス] `hf-qwen3-1.7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2467.2 [低][カタログ] `hf-qwen3-1.7b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2467.2.1 [低][Python] `hf-qwen3-1.7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2467.2.2 [低][UI] `hf-qwen3-1.7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2467.3 [低][検証] `hf-qwen3-1.7b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2467.3.1 [低][テスト] `hf-qwen3-1.7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2467.3.2 [低][CI] `hf-qwen3-1.7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2468 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-1.7b-thinking`（Spark-X2.5 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2468.1 [低][カタログ] `hf-spark-x2.5-1.7b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2468.1.1 [低][検証] `hf-spark-x2.5-1.7b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2468.1.2 [低][ライセンス] `hf-spark-x2.5-1.7b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2468.2 [低][カタログ] `hf-spark-x2.5-1.7b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2468.2.1 [低][Python] `hf-spark-x2.5-1.7b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2468.2.2 [低][UI] `hf-spark-x2.5-1.7b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2468.3 [低][検証] `hf-spark-x2.5-1.7b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2468.3.1 [低][テスト] `hf-spark-x2.5-1.7b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2468.3.2 [低][CI] `hf-spark-x2.5-1.7b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2469 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-1.7b`（Spark-X2.5 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2469.1 [低][カタログ] `hf-spark-x2.5-1.7b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2469.1.1 [低][検証] `hf-spark-x2.5-1.7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2469.1.2 [低][ライセンス] `hf-spark-x2.5-1.7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2469.2 [低][カタログ] `hf-spark-x2.5-1.7b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2469.2.1 [低][Python] `hf-spark-x2.5-1.7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2469.2.2 [低][UI] `hf-spark-x2.5-1.7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2469.3 [低][検証] `hf-spark-x2.5-1.7b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2469.3.1 [低][テスト] `hf-spark-x2.5-1.7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2469.3.2 [低][CI] `hf-spark-x2.5-1.7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2470 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-1.7b-thinking`（Spark-X2.6 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2470.1 [低][カタログ] `hf-spark-x2.6-1.7b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2470.1.1 [低][検証] `hf-spark-x2.6-1.7b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2470.1.2 [低][ライセンス] `hf-spark-x2.6-1.7b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2470.2 [低][カタログ] `hf-spark-x2.6-1.7b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2470.2.1 [低][Python] `hf-spark-x2.6-1.7b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2470.2.2 [低][UI] `hf-spark-x2.6-1.7b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2470.3 [低][検証] `hf-spark-x2.6-1.7b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2470.3.1 [低][テスト] `hf-spark-x2.6-1.7b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2470.3.2 [低][CI] `hf-spark-x2.6-1.7b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2471 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-1.7b`（Spark-X2.6 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2471.1 [低][カタログ] `hf-spark-x2.6-1.7b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2471.1.1 [低][検証] `hf-spark-x2.6-1.7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2471.1.2 [低][ライセンス] `hf-spark-x2.6-1.7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2471.2 [低][カタログ] `hf-spark-x2.6-1.7b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2471.2.1 [低][Python] `hf-spark-x2.6-1.7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2471.2.2 [低][UI] `hf-spark-x2.6-1.7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2471.3 [低][検証] `hf-spark-x2.6-1.7b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2471.3.1 [低][テスト] `hf-spark-x2.6-1.7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2471.3.2 [低][CI] `hf-spark-x2.6-1.7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2472 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-qwen-1.5b-multilingual`（Lightblue DeepSeek-R1 Distill Qwen 1.5B Multilingual）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2472.1 [低][カタログ] `hf-deepseek-r1-qwen-1.5b-multilingual` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2472.1.1 [低][検証] `hf-deepseek-r1-qwen-1.5b-multilingual` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2472.1.2 [低][ライセンス] `hf-deepseek-r1-qwen-1.5b-multilingual` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2472.2 [低][カタログ] `hf-deepseek-r1-qwen-1.5b-multilingual` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2472.2.1 [低][Python] `hf-deepseek-r1-qwen-1.5b-multilingual` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2472.2.2 [低][UI] `hf-deepseek-r1-qwen-1.5b-multilingual` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2472.3 [低][検証] `hf-deepseek-r1-qwen-1.5b-multilingual` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2472.3.1 [低][テスト] `hf-deepseek-r1-qwen-1.5b-multilingual` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2472.3.2 [低][CI] `hf-deepseek-r1-qwen-1.5b-multilingual` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2473 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-1.8b-instruct3`（llm-jp-3 1.8B instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2473.1 [低][カタログ] `hf-llm-jp-3-1.8b-instruct3` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2473.1.1 [低][検証] `hf-llm-jp-3-1.8b-instruct3` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2473.1.2 [低][ライセンス] `hf-llm-jp-3-1.8b-instruct3` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2473.2 [低][カタログ] `hf-llm-jp-3-1.8b-instruct3` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2473.2.1 [低][Python] `hf-llm-jp-3-1.8b-instruct3` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2473.2.2 [低][UI] `hf-llm-jp-3-1.8b-instruct3` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2473.3 [低][検証] `hf-llm-jp-3-1.8b-instruct3` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2473.3.1 [低][テスト] `hf-llm-jp-3-1.8b-instruct3` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2473.3.2 [低][CI] `hf-llm-jp-3-1.8b-instruct3` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2474 [低][カタログ][検証] カタログモデル `hf-llm-jp-3.1-1.8b-instruct4`（llm-jp-3.1 1.8B instruct4）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2474.1 [低][カタログ] `hf-llm-jp-3.1-1.8b-instruct4` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2474.1.1 [低][検証] `hf-llm-jp-3.1-1.8b-instruct4` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2474.1.2 [低][ライセンス] `hf-llm-jp-3.1-1.8b-instruct4` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2474.2 [低][カタログ] `hf-llm-jp-3.1-1.8b-instruct4` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2474.2.1 [低][Python] `hf-llm-jp-3.1-1.8b-instruct4` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2474.2.2 [低][UI] `hf-llm-jp-3.1-1.8b-instruct4` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2474.3 [低][検証] `hf-llm-jp-3.1-1.8b-instruct4` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2474.3.1 [低][テスト] `hf-llm-jp-3.1-1.8b-instruct4` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2474.3.2 [低][CI] `hf-llm-jp-3.1-1.8b-instruct4` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2475 [低][カタログ][検証] カタログモデル `hf-qwen3.5-2b-thinking`（Alibaba Qwen3.5 2B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2475.1 [低][カタログ] `hf-qwen3.5-2b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2475.1.1 [低][検証] `hf-qwen3.5-2b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2475.1.2 [低][ライセンス] `hf-qwen3.5-2b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2475.2 [低][カタログ] `hf-qwen3.5-2b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2475.2.1 [低][Python] `hf-qwen3.5-2b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2475.2.2 [低][UI] `hf-qwen3.5-2b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2475.3 [低][検証] `hf-qwen3.5-2b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2475.3.1 [低][テスト] `hf-qwen3.5-2b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2475.3.2 [低][CI] `hf-qwen3.5-2b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2476 [低][カタログ][検証] カタログモデル `hf-qwen3.5-2b`（Alibaba Qwen3.5 2B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2476.1 [低][カタログ] `hf-qwen3.5-2b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2476.1.1 [低][検証] `hf-qwen3.5-2b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2476.1.2 [低][ライセンス] `hf-qwen3.5-2b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2476.2 [低][カタログ] `hf-qwen3.5-2b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2476.2.1 [低][Python] `hf-qwen3.5-2b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2476.2.2 [低][UI] `hf-qwen3.5-2b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2476.3 [低][検証] `hf-qwen3.5-2b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2476.3.1 [低][テスト] `hf-qwen3.5-2b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2476.3.2 [低][CI] `hf-qwen3.5-2b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2477 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-8b`（Prism ML Ternary Bonsai 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2477.1 [低][カタログ] `hf-ternary-bonsai-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2477.1.1 [低][検証] `hf-ternary-bonsai-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2477.1.2 [低][ライセンス] `hf-ternary-bonsai-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2477.2 [低][カタログ] `hf-ternary-bonsai-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2477.2.1 [低][Python] `hf-ternary-bonsai-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2477.2.2 [低][UI] `hf-ternary-bonsai-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2477.3 [低][検証] `hf-ternary-bonsai-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2477.3.1 [低][テスト] `hf-ternary-bonsai-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2477.3.2 [低][CI] `hf-ternary-bonsai-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2478 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-2b`（PFN PLaMo 3 Translate 2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2478.1 [低][カタログ] `hf-plamo-3-translate-2b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2478.1.1 [低][検証] `hf-plamo-3-translate-2b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2478.1.2 [低][ライセンス] `hf-plamo-3-translate-2b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2478.2 [低][カタログ] `hf-plamo-3-translate-2b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2478.2.1 [低][Python] `hf-plamo-3-translate-2b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2478.2.2 [低][UI] `hf-plamo-3-translate-2b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2478.3 [低][検証] `hf-plamo-3-translate-2b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2478.3.1 [低][テスト] `hf-plamo-3-translate-2b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2478.3.2 [低][CI] `hf-plamo-3-translate-2b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2479 [低][カタログ][検証] カタログモデル `hf-gemma-4-e2b`（Google Gemma 4 E2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2479.1 [低][カタログ] `hf-gemma-4-e2b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2479.1.1 [低][検証] `hf-gemma-4-e2b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2479.1.2 [低][ライセンス] `hf-gemma-4-e2b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2479.2 [低][カタログ] `hf-gemma-4-e2b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2479.2.1 [低][Python] `hf-gemma-4-e2b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2479.2.2 [低][UI] `hf-gemma-4-e2b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2479.3 [低][検証] `hf-gemma-4-e2b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2479.3.1 [低][テスト] `hf-gemma-4-e2b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2479.3.2 [低][CI] `hf-gemma-4-e2b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2480 [低][カタログ][検証] カタログモデル `hf-plamo-3-nict-2b-base`（PFN PLaMo 3 NICT 2B base）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2480.1 [低][カタログ] `hf-plamo-3-nict-2b-base` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2480.1.1 [低][検証] `hf-plamo-3-nict-2b-base` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2480.1.2 [低][ライセンス] `hf-plamo-3-nict-2b-base` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2480.2 [低][カタログ] `hf-plamo-3-nict-2b-base` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2480.2.1 [低][Python] `hf-plamo-3-nict-2b-base` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2480.2.2 [低][UI] `hf-plamo-3-nict-2b-base` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2480.3 [低][検証] `hf-plamo-3-nict-2b-base` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2480.3.1 [低][テスト] `hf-plamo-3-nict-2b-base` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2480.3.2 [低][CI] `hf-plamo-3-nict-2b-base` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2481 [低][カタログ][検証] カタログモデル `hf-gemma-2-2b-jpn`（Google Gemma 2 2B JPN）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2481.1 [低][カタログ] `hf-gemma-2-2b-jpn` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2481.1.1 [低][検証] `hf-gemma-2-2b-jpn` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2481.1.2 [低][ライセンス] `hf-gemma-2-2b-jpn` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2481.2 [低][カタログ] `hf-gemma-2-2b-jpn` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2481.2.1 [低][Python] `hf-gemma-2-2b-jpn` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2481.2.2 [低][UI] `hf-gemma-2-2b-jpn` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2481.3 [低][検証] `hf-gemma-2-2b-jpn` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2481.3.1 [低][テスト] `hf-gemma-2-2b-jpn` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2481.3.2 [低][CI] `hf-gemma-2-2b-jpn` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2482 [低][カタログ][検証] カタログモデル `hf-lfm2.5-2.6b`（Liquid AI LFM2.5 2.6B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2482.1 [低][カタログ] `hf-lfm2.5-2.6b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2482.1.1 [低][検証] `hf-lfm2.5-2.6b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2482.1.2 [低][ライセンス] `hf-lfm2.5-2.6b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2482.2 [低][カタログ] `hf-lfm2.5-2.6b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2482.2.1 [低][Python] `hf-lfm2.5-2.6b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2482.2.2 [低][UI] `hf-lfm2.5-2.6b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2482.3 [低][検証] `hf-lfm2.5-2.6b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2482.3.1 [低][テスト] `hf-lfm2.5-2.6b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2482.3.2 [低][CI] `hf-lfm2.5-2.6b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2483 [低][カタログ][検証] カタログモデル `hf-qwen2.5-3b-instruct`（Alibaba Qwen2.5 3B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2483.1 [低][カタログ] `hf-qwen2.5-3b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2483.1.1 [低][検証] `hf-qwen2.5-3b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2483.1.2 [低][ライセンス] `hf-qwen2.5-3b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2483.2 [低][カタログ] `hf-qwen2.5-3b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2483.2.1 [低][Python] `hf-qwen2.5-3b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2483.2.2 [低][UI] `hf-qwen2.5-3b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2483.3 [低][検証] `hf-qwen2.5-3b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2483.3.1 [低][テスト] `hf-qwen2.5-3b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2483.3.2 [低][CI] `hf-qwen2.5-3b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2484 [低][カタログ][検証] カタログモデル `hf-smollm3-3b-thinking`（Hugging Face SmolLM3 3B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2484.1 [低][カタログ] `hf-smollm3-3b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2484.1.1 [低][検証] `hf-smollm3-3b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2484.1.2 [低][ライセンス] `hf-smollm3-3b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2484.2 [低][カタログ] `hf-smollm3-3b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2484.2.1 [低][Python] `hf-smollm3-3b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2484.2.2 [低][UI] `hf-smollm3-3b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2484.3 [低][検証] `hf-smollm3-3b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2484.3.1 [低][テスト] `hf-smollm3-3b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2484.3.2 [低][CI] `hf-smollm3-3b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2485 [低][カタログ][検証] カタログモデル `hf-smollm3-3b`（Hugging Face SmolLM3 3B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2485.1 [低][カタログ] `hf-smollm3-3b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2485.1.1 [低][検証] `hf-smollm3-3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2485.1.2 [低][ライセンス] `hf-smollm3-3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2485.2 [低][カタログ] `hf-smollm3-3b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2485.2.1 [低][Python] `hf-smollm3-3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2485.2.2 [低][UI] `hf-smollm3-3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2485.3 [低][検証] `hf-smollm3-3b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2485.3.1 [低][テスト] `hf-smollm3-3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2485.3.2 [低][CI] `hf-smollm3-3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2486 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-llama3.2-3b`（Llama 3.2 Shisa V2.1 3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2486.1 [低][カタログ] `hf-shisa-v2.1-llama3.2-3b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2486.1.1 [低][検証] `hf-shisa-v2.1-llama3.2-3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2486.1.2 [低][ライセンス] `hf-shisa-v2.1-llama3.2-3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2486.2 [低][カタログ] `hf-shisa-v2.1-llama3.2-3b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2486.2.1 [低][Python] `hf-shisa-v2.1-llama3.2-3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2486.2.2 [低][UI] `hf-shisa-v2.1-llama3.2-3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2486.3 [低][検証] `hf-shisa-v2.1-llama3.2-3b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2486.3.1 [低][テスト] `hf-shisa-v2.1-llama3.2-3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2486.3.2 [低][CI] `hf-shisa-v2.1-llama3.2-3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2487 [低][カタログ][検証] カタログモデル `hf-ezo-llama-3.2-3b-instruct-dpoe`（AXCXEPT EZO Llama 3.2 3B Instruct dpoE）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2487.1 [低][カタログ] `hf-ezo-llama-3.2-3b-instruct-dpoe` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2487.1.1 [低][検証] `hf-ezo-llama-3.2-3b-instruct-dpoe` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2487.1.2 [低][ライセンス] `hf-ezo-llama-3.2-3b-instruct-dpoe` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2487.2 [低][カタログ] `hf-ezo-llama-3.2-3b-instruct-dpoe` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2487.2.1 [低][Python] `hf-ezo-llama-3.2-3b-instruct-dpoe` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2487.2.2 [低][UI] `hf-ezo-llama-3.2-3b-instruct-dpoe` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2487.3 [低][検証] `hf-ezo-llama-3.2-3b-instruct-dpoe` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2487.3.1 [低][テスト] `hf-ezo-llama-3.2-3b-instruct-dpoe` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2487.3.2 [低][CI] `hf-ezo-llama-3.2-3b-instruct-dpoe` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2488 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-3b`（SB Intuitions sarashina2.2 3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2488.1 [低][カタログ] `hf-sarashina2.2-3b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2488.1.1 [低][検証] `hf-sarashina2.2-3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2488.1.2 [低][ライセンス] `hf-sarashina2.2-3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2488.2 [低][カタログ] `hf-sarashina2.2-3b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2488.2.1 [低][Python] `hf-sarashina2.2-3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2488.2.2 [低][UI] `hf-sarashina2.2-3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2488.3 [低][検証] `hf-sarashina2.2-3b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2488.3.1 [低][テスト] `hf-sarashina2.2-3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2488.3.2 [低][CI] `hf-sarashina2.2-3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2489 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-3b-instruct`（SB Intuitions sarashina2.2 3B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2489.1 [低][カタログ] `hf-sarashina2.2-3b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2489.1.1 [低][検証] `hf-sarashina2.2-3b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2489.1.2 [低][ライセンス] `hf-sarashina2.2-3b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2489.2 [低][カタログ] `hf-sarashina2.2-3b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2489.2.1 [低][Python] `hf-sarashina2.2-3b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2489.2.2 [低][UI] `hf-sarashina2.2-3b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2489.3 [低][検証] `hf-sarashina2.2-3b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2489.3.1 [低][テスト] `hf-sarashina2.2-3b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2489.3.2 [低][CI] `hf-sarashina2.2-3b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2490 [低][カタログ][検証] カタログモデル `hf-cat-translate-3.3b`（CyberAgent CAT-Translate 3.3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2490.1 [低][カタログ] `hf-cat-translate-3.3b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2490.1.1 [低][検証] `hf-cat-translate-3.3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2490.1.2 [低][ライセンス] `hf-cat-translate-3.3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2490.2 [低][カタログ] `hf-cat-translate-3.3b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2490.2.1 [低][Python] `hf-cat-translate-3.3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2490.2.2 [低][UI] `hf-cat-translate-3.3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2490.3 [低][検証] `hf-cat-translate-3.3b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2490.3.1 [低][テスト] `hf-cat-translate-3.3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2490.3.2 [低][CI] `hf-cat-translate-3.3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2491 [低][カタログ][検証] カタログモデル `hf-bonsai-27b-thinking`（Prism ML Bonsai 27B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2491.1 [低][カタログ] `hf-bonsai-27b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2491.1.1 [低][検証] `hf-bonsai-27b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2491.1.2 [低][ライセンス] `hf-bonsai-27b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2491.2 [低][カタログ] `hf-bonsai-27b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2491.2.1 [低][Python] `hf-bonsai-27b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2491.2.2 [低][UI] `hf-bonsai-27b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2491.3 [低][検証] `hf-bonsai-27b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2491.3.1 [低][テスト] `hf-bonsai-27b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2491.3.2 [低][CI] `hf-bonsai-27b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2492 [低][カタログ][検証] カタログモデル `hf-bonsai-27b`（Prism ML Bonsai 27B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2492.1 [低][カタログ] `hf-bonsai-27b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2492.1.1 [低][検証] `hf-bonsai-27b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2492.1.2 [低][ライセンス] `hf-bonsai-27b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2492.2 [低][カタログ] `hf-bonsai-27b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2492.2.1 [低][Python] `hf-bonsai-27b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2492.2.2 [低][UI] `hf-bonsai-27b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2492.3 [低][検証] `hf-bonsai-27b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2492.3.1 [低][テスト] `hf-bonsai-27b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2492.3.2 [低][CI] `hf-bonsai-27b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2493 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-3.6b`（LINE japanese-large-lm 3.6B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2493.1 [低][カタログ] `hf-japanese-large-lm-3.6b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2493.1.1 [低][検証] `hf-japanese-large-lm-3.6b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2493.1.2 [低][ライセンス] `hf-japanese-large-lm-3.6b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2493.2 [低][カタログ] `hf-japanese-large-lm-3.6b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2493.2.1 [低][Python] `hf-japanese-large-lm-3.6b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2493.2.2 [低][UI] `hf-japanese-large-lm-3.6b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2493.3 [低][検証] `hf-japanese-large-lm-3.6b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2493.3.1 [低][テスト] `hf-japanese-large-lm-3.6b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2493.3.2 [低][CI] `hf-japanese-large-lm-3.6b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2494 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-3.6b-instruction-sft`（LINE japanese-large-lm 3.6B instruction-sft）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2494.1 [低][カタログ] `hf-japanese-large-lm-3.6b-instruction-sft` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2494.1.1 [低][検証] `hf-japanese-large-lm-3.6b-instruction-sft` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2494.1.2 [低][ライセンス] `hf-japanese-large-lm-3.6b-instruction-sft` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2494.2 [低][カタログ] `hf-japanese-large-lm-3.6b-instruction-sft` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2494.2.1 [低][Python] `hf-japanese-large-lm-3.6b-instruction-sft` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2494.2.2 [低][UI] `hf-japanese-large-lm-3.6b-instruction-sft` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2494.3 [低][検証] `hf-japanese-large-lm-3.6b-instruction-sft` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2494.3.1 [低][テスト] `hf-japanese-large-lm-3.6b-instruction-sft` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2494.3.2 [低][CI] `hf-japanese-large-lm-3.6b-instruction-sft` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2495 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-neox-3.6b-instruction-ppo`（rinna japanese-gpt-neox 3.6B instruction-ppo）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2495.1 [低][カタログ] `hf-japanese-gpt-neox-3.6b-instruction-ppo` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2495.1.1 [低][検証] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2495.1.2 [低][ライセンス] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2495.2 [低][カタログ] `hf-japanese-gpt-neox-3.6b-instruction-ppo` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2495.2.1 [低][Python] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2495.2.2 [低][UI] `hf-japanese-gpt-neox-3.6b-instruction-ppo` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2495.3 [低][検証] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2495.3.1 [低][テスト] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2495.3.2 [低][CI] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2496 [低][カタログ][検証] カタログモデル `hf-granite-4.2-3b-thinking`（IBM Granite 4.2 3B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2496.1 [低][カタログ] `hf-granite-4.2-3b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2496.1.1 [低][検証] `hf-granite-4.2-3b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2496.1.2 [低][ライセンス] `hf-granite-4.2-3b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2496.2 [低][カタログ] `hf-granite-4.2-3b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2496.2.1 [低][Python] `hf-granite-4.2-3b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2496.2.2 [低][UI] `hf-granite-4.2-3b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2496.3 [低][検証] `hf-granite-4.2-3b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2496.3.1 [低][テスト] `hf-granite-4.2-3b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2496.3.2 [低][CI] `hf-granite-4.2-3b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2497 [低][カタログ][検証] カタログモデル `hf-granite-4.2-3b`（IBM Granite 4.2 3B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2497.1 [低][カタログ] `hf-granite-4.2-3b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2497.1.1 [低][検証] `hf-granite-4.2-3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2497.1.2 [低][ライセンス] `hf-granite-4.2-3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2497.2 [低][カタログ] `hf-granite-4.2-3b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2497.2.1 [低][Python] `hf-granite-4.2-3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2497.2.2 [低][UI] `hf-granite-4.2-3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2497.3 [低][検証] `hf-granite-4.2-3b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2497.3.1 [低][テスト] `hf-granite-4.2-3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2497.3.2 [低][CI] `hf-granite-4.2-3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2498 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct3`（llm-jp-3 3.7B instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2498.1 [低][カタログ] `hf-llm-jp-3-3.7b-instruct3` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2498.1.1 [低][検証] `hf-llm-jp-3-3.7b-instruct3` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2498.1.2 [低][ライセンス] `hf-llm-jp-3-3.7b-instruct3` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2498.2 [低][カタログ] `hf-llm-jp-3-3.7b-instruct3` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2498.2.1 [低][Python] `hf-llm-jp-3-3.7b-instruct3` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2498.2.2 [低][UI] `hf-llm-jp-3-3.7b-instruct3` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2498.3 [低][検証] `hf-llm-jp-3-3.7b-instruct3` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2498.3.1 [低][テスト] `hf-llm-jp-3-3.7b-instruct3` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2498.3.2 [低][CI] `hf-llm-jp-3-3.7b-instruct3` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2499 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct-ezo-common`（AXCXEPT llm-jp-3 3.7B instruct EZO Common）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2499.1 [低][カタログ] `hf-llm-jp-3-3.7b-instruct-ezo-common` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2499.1.1 [低][検証] `hf-llm-jp-3-3.7b-instruct-ezo-common` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2499.1.2 [低][ライセンス] `hf-llm-jp-3-3.7b-instruct-ezo-common` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2499.2 [低][カタログ] `hf-llm-jp-3-3.7b-instruct-ezo-common` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2499.2.1 [低][Python] `hf-llm-jp-3-3.7b-instruct-ezo-common` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2499.2.2 [低][UI] `hf-llm-jp-3-3.7b-instruct-ezo-common` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2499.3 [低][検証] `hf-llm-jp-3-3.7b-instruct-ezo-common` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2499.3.1 [低][テスト] `hf-llm-jp-3-3.7b-instruct-ezo-common` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2499.3.2 [低][CI] `hf-llm-jp-3-3.7b-instruct-ezo-common` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2500 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct-ezo-humanities`（AXCXEPT llm-jp-3 3.7B instruct EZO Humanities）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2500.1 [低][カタログ] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2500.1.1 [低][検証] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2500.1.2 [低][ライセンス] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2500.2 [低][カタログ] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2500.2.1 [低][Python] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2500.2.2 [低][UI] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2500.3 [低][検証] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2500.3.1 [低][テスト] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2500.3.2 [低][CI] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2501 [低][カタログ][検証] カタログモデル `hf-phi-4-mini-instruct`（Microsoft Phi-4 mini Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2501.1 [低][カタログ] `hf-phi-4-mini-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2501.1.1 [低][検証] `hf-phi-4-mini-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2501.1.2 [低][ライセンス] `hf-phi-4-mini-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2501.2 [低][カタログ] `hf-phi-4-mini-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2501.2.1 [低][Python] `hf-phi-4-mini-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2501.2.2 [低][UI] `hf-phi-4-mini-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2501.3 [低][検証] `hf-phi-4-mini-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2501.3.1 [低][テスト] `hf-phi-4-mini-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2501.3.2 [低][CI] `hf-phi-4-mini-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2502 [低][カタログ][検証] カタログモデル `hf-gemma-3-4b`（Google Gemma 3 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2502.1 [低][カタログ] `hf-gemma-3-4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2502.1.1 [低][検証] `hf-gemma-3-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2502.1.2 [低][ライセンス] `hf-gemma-3-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2502.2 [低][カタログ] `hf-gemma-3-4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2502.2.1 [低][Python] `hf-gemma-3-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2502.2.2 [低][UI] `hf-gemma-3-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2502.3 [低][検証] `hf-gemma-3-4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2502.3.1 [低][テスト] `hf-gemma-3-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2502.3.2 [低][CI] `hf-gemma-3-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2503 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-thinking`（Alibaba Qwen3 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2503.1 [低][カタログ] `hf-qwen3-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2503.1.1 [低][検証] `hf-qwen3-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2503.1.2 [低][ライセンス] `hf-qwen3-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2503.2 [低][カタログ] `hf-qwen3-4b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2503.2.1 [低][Python] `hf-qwen3-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2503.2.2 [低][UI] `hf-qwen3-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2503.3 [低][検証] `hf-qwen3-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2503.3.1 [低][テスト] `hf-qwen3-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2503.3.2 [低][CI] `hf-qwen3-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2504 [低][カタログ][検証] カタログモデル `hf-qwen3-4b`（Alibaba Qwen3 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2504.1 [低][カタログ] `hf-qwen3-4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2504.1.1 [低][検証] `hf-qwen3-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2504.1.2 [低][ライセンス] `hf-qwen3-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2504.2 [低][カタログ] `hf-qwen3-4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2504.2.1 [低][Python] `hf-qwen3-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2504.2.2 [低][UI] `hf-qwen3-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2504.3 [低][検証] `hf-qwen3-4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2504.3.1 [低][テスト] `hf-qwen3-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2504.3.2 [低][CI] `hf-qwen3-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2505 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-instruct-2507`（Alibaba Qwen3 4B Instruct 2507）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2505.1 [低][カタログ] `hf-qwen3-4b-instruct-2507` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2505.1.1 [低][検証] `hf-qwen3-4b-instruct-2507` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2505.1.2 [低][ライセンス] `hf-qwen3-4b-instruct-2507` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2505.2 [低][カタログ] `hf-qwen3-4b-instruct-2507` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2505.2.1 [低][Python] `hf-qwen3-4b-instruct-2507` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2505.2.2 [低][UI] `hf-qwen3-4b-instruct-2507` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2505.3 [低][検証] `hf-qwen3-4b-instruct-2507` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2505.3.1 [低][テスト] `hf-qwen3-4b-instruct-2507` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2505.3.2 [低][CI] `hf-qwen3-4b-instruct-2507` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2506 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-thinking-2507`（Alibaba Qwen3 4B Thinking 2507）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2506.1 [低][カタログ] `hf-qwen3-4b-thinking-2507` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2506.1.1 [低][検証] `hf-qwen3-4b-thinking-2507` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2506.1.2 [低][ライセンス] `hf-qwen3-4b-thinking-2507` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2506.2 [低][カタログ] `hf-qwen3-4b-thinking-2507` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2506.2.1 [低][Python] `hf-qwen3-4b-thinking-2507` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2506.2.2 [低][UI] `hf-qwen3-4b-thinking-2507` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2506.3 [低][検証] `hf-qwen3-4b-thinking-2507` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2506.3.1 [低][テスト] `hf-qwen3-4b-thinking-2507` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2506.3.2 [低][CI] `hf-qwen3-4b-thinking-2507` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2507 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b-thinking`（Spark-X2.5 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2507.1 [低][カタログ] `hf-spark-x2.5-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2507.1.1 [低][検証] `hf-spark-x2.5-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2507.1.2 [低][ライセンス] `hf-spark-x2.5-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2507.2 [低][カタログ] `hf-spark-x2.5-4b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2507.2.1 [低][Python] `hf-spark-x2.5-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2507.2.2 [低][UI] `hf-spark-x2.5-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2507.3 [低][検証] `hf-spark-x2.5-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2507.3.1 [低][テスト] `hf-spark-x2.5-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2507.3.2 [低][CI] `hf-spark-x2.5-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2508 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b`（Spark-X2.5 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2508.1 [低][カタログ] `hf-spark-x2.5-4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2508.1.1 [低][検証] `hf-spark-x2.5-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2508.1.2 [低][ライセンス] `hf-spark-x2.5-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2508.2 [低][カタログ] `hf-spark-x2.5-4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2508.2.1 [低][Python] `hf-spark-x2.5-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2508.2.2 [低][UI] `hf-spark-x2.5-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2508.3 [低][検証] `hf-spark-x2.5-4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2508.3.1 [低][テスト] `hf-spark-x2.5-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2508.3.2 [低][CI] `hf-spark-x2.5-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2509 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-4b-thinking`（Spark-X2.6 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2509.1 [低][カタログ] `hf-spark-x2.6-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2509.1.1 [低][検証] `hf-spark-x2.6-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2509.1.2 [低][ライセンス] `hf-spark-x2.6-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2509.2 [低][カタログ] `hf-spark-x2.6-4b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2509.2.1 [低][Python] `hf-spark-x2.6-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2509.2.2 [低][UI] `hf-spark-x2.6-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2509.3 [低][検証] `hf-spark-x2.6-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2509.3.1 [低][テスト] `hf-spark-x2.6-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2509.3.2 [低][CI] `hf-spark-x2.6-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2510 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-4b`（Spark-X2.6 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2510.1 [低][カタログ] `hf-spark-x2.6-4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2510.1.1 [低][検証] `hf-spark-x2.6-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2510.1.2 [低][ライセンス] `hf-spark-x2.6-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2510.2 [低][カタログ] `hf-spark-x2.6-4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2510.2.1 [低][Python] `hf-spark-x2.6-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2510.2.2 [低][UI] `hf-spark-x2.6-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2510.3 [低][検証] `hf-spark-x2.6-4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2510.3.1 [低][テスト] `hf-spark-x2.6-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2510.3.2 [低][CI] `hf-spark-x2.6-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2511 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b-japanese`（Atemoya Spark-X2.5 4B Japanese）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2511.1 [低][カタログ] `hf-spark-x2.5-4b-japanese` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2511.1.1 [低][検証] `hf-spark-x2.5-4b-japanese` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2511.1.2 [低][ライセンス] `hf-spark-x2.5-4b-japanese` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2511.2 [低][カタログ] `hf-spark-x2.5-4b-japanese` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2511.2.1 [低][Python] `hf-spark-x2.5-4b-japanese` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2511.2.2 [低][UI] `hf-spark-x2.5-4b-japanese` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2511.3 [低][検証] `hf-spark-x2.5-4b-japanese` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2511.3.1 [低][テスト] `hf-spark-x2.5-4b-japanese` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2511.3.2 [低][CI] `hf-spark-x2.5-4b-japanese` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2512 [低][カタログ][検証] カタログモデル `hf-qwen3.5-4b-thinking`（Alibaba Qwen3.5 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2512.1 [低][カタログ] `hf-qwen3.5-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2512.1.1 [低][検証] `hf-qwen3.5-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2512.1.2 [低][ライセンス] `hf-qwen3.5-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2512.2 [低][カタログ] `hf-qwen3.5-4b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2512.2.1 [低][Python] `hf-qwen3.5-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2512.2.2 [低][UI] `hf-qwen3.5-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2512.3 [低][検証] `hf-qwen3.5-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2512.3.1 [低][テスト] `hf-qwen3.5-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2512.3.2 [低][CI] `hf-qwen3.5-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2513 [低][カタログ][検証] カタログモデル `hf-qwen3.5-4b`（Alibaba Qwen3.5 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2513.1 [低][カタログ] `hf-qwen3.5-4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2513.1.1 [低][検証] `hf-qwen3.5-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2513.1.2 [低][ライセンス] `hf-qwen3.5-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2513.2 [低][カタログ] `hf-qwen3.5-4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2513.2.1 [低][Python] `hf-qwen3.5-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2513.2.2 [低][UI] `hf-qwen3.5-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2513.3 [低][検証] `hf-qwen3.5-4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2513.3.1 [低][テスト] `hf-qwen3.5-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2513.3.2 [低][CI] `hf-qwen3.5-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2514 [低][カタログ][検証] カタログモデル `hf-neohorse-1-4b-thinking`（TokenRhythm NeoHorse-1 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2514.1 [低][カタログ] `hf-neohorse-1-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2514.1.1 [低][検証] `hf-neohorse-1-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2514.1.2 [低][ライセンス] `hf-neohorse-1-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2514.2 [低][カタログ] `hf-neohorse-1-4b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2514.2.1 [低][Python] `hf-neohorse-1-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2514.2.2 [低][UI] `hf-neohorse-1-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2514.3 [低][検証] `hf-neohorse-1-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2514.3.1 [低][テスト] `hf-neohorse-1-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2514.3.2 [低][CI] `hf-neohorse-1-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2515 [低][カタログ][検証] カタログモデル `hf-neohorse-1-4b`（TokenRhythm NeoHorse-1 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2515.1 [低][カタログ] `hf-neohorse-1-4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2515.1.1 [低][検証] `hf-neohorse-1-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2515.1.2 [低][ライセンス] `hf-neohorse-1-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2515.2 [低][カタログ] `hf-neohorse-1-4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2515.2.1 [低][Python] `hf-neohorse-1-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2515.2.2 [低][UI] `hf-neohorse-1-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2515.3 [低][検証] `hf-neohorse-1-4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2515.3.1 [低][テスト] `hf-neohorse-1-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2515.3.2 [低][CI] `hf-neohorse-1-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2516 [低][カタログ][検証] カタログモデル `hf-agents-a1-4b-thinking`（Shanghai AI Lab Agents-A1 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2516.1 [低][カタログ] `hf-agents-a1-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2516.1.1 [低][検証] `hf-agents-a1-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2516.1.2 [低][ライセンス] `hf-agents-a1-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2516.2 [低][カタログ] `hf-agents-a1-4b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2516.2.1 [低][Python] `hf-agents-a1-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2516.2.2 [低][UI] `hf-agents-a1-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2516.3 [低][検証] `hf-agents-a1-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2516.3.1 [低][テスト] `hf-agents-a1-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2516.3.2 [低][CI] `hf-agents-a1-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2517 [低][カタログ][検証] カタログモデル `hf-agents-a1-4b`（Shanghai AI Lab Agents-A1 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2517.1 [低][カタログ] `hf-agents-a1-4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2517.1.1 [低][検証] `hf-agents-a1-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2517.1.2 [低][ライセンス] `hf-agents-a1-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2517.2 [低][カタログ] `hf-agents-a1-4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2517.2.1 [低][Python] `hf-agents-a1-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2517.2.2 [低][UI] `hf-agents-a1-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2517.3 [低][検証] `hf-agents-a1-4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2517.3.1 [低][テスト] `hf-agents-a1-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2517.3.2 [低][CI] `hf-agents-a1-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2518 [低][カタログ][検証] カタログモデル `hf-gemma-4-e4b`（Google Gemma 4 E4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2518.1 [低][カタログ] `hf-gemma-4-e4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2518.1.1 [低][検証] `hf-gemma-4-e4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2518.1.2 [低][ライセンス] `hf-gemma-4-e4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2518.2 [低][カタログ] `hf-gemma-4-e4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2518.2.1 [低][Python] `hf-gemma-4-e4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2518.2.2 [低][UI] `hf-gemma-4-e4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2518.3 [低][検証] `hf-gemma-4-e4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2518.3.1 [低][テスト] `hf-gemma-4-e4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2518.3.2 [低][CI] `hf-gemma-4-e4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2519 [低][カタログ][検証] カタログモデル `hf-llm-jp-4.1-8b-thinking`（llm-jp-4.1 8B thinking）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2519.1 [低][カタログ] `hf-llm-jp-4.1-8b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2519.1.1 [低][検証] `hf-llm-jp-4.1-8b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2519.1.2 [低][ライセンス] `hf-llm-jp-4.1-8b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2519.2 [低][カタログ] `hf-llm-jp-4.1-8b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2519.2.1 [低][Python] `hf-llm-jp-4.1-8b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2519.2.2 [低][UI] `hf-llm-jp-4.1-8b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2519.3 [低][検証] `hf-llm-jp-4.1-8b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2519.3.1 [低][テスト] `hf-llm-jp-4.1-8b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2519.3.2 [低][CI] `hf-llm-jp-4.1-8b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2520 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-8b`（PFN PLaMo 3 Translate 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2520.1 [低][カタログ] `hf-plamo-3-translate-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2520.1.1 [低][検証] `hf-plamo-3-translate-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2520.1.2 [低][ライセンス] `hf-plamo-3-translate-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2520.2 [低][カタログ] `hf-plamo-3-translate-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2520.2.1 [低][Python] `hf-plamo-3-translate-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2520.2.2 [低][UI] `hf-plamo-3-translate-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2520.3 [低][検証] `hf-plamo-3-translate-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2520.3.1 [低][テスト] `hf-plamo-3-translate-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2520.3.2 [低][CI] `hf-plamo-3-translate-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2521 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-2-27b-thinking`（Prism ML Ternary Bonsai 2 27B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2521.1 [低][カタログ] `hf-ternary-bonsai-2-27b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2521.1.1 [低][検証] `hf-ternary-bonsai-2-27b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2521.1.2 [低][ライセンス] `hf-ternary-bonsai-2-27b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2521.2 [低][カタログ] `hf-ternary-bonsai-2-27b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2521.2.1 [低][Python] `hf-ternary-bonsai-2-27b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2521.2.2 [低][UI] `hf-ternary-bonsai-2-27b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2521.3 [低][検証] `hf-ternary-bonsai-2-27b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2521.3.1 [低][テスト] `hf-ternary-bonsai-2-27b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2521.3.2 [低][CI] `hf-ternary-bonsai-2-27b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2522 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-2-27b`（Prism ML Ternary Bonsai 2 27B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2522.1 [低][カタログ] `hf-ternary-bonsai-2-27b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2522.1.1 [低][検証] `hf-ternary-bonsai-2-27b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2522.1.2 [低][ライセンス] `hf-ternary-bonsai-2-27b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2522.2 [低][カタログ] `hf-ternary-bonsai-2-27b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2522.2.1 [低][Python] `hf-ternary-bonsai-2-27b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2522.2.2 [低][UI] `hf-ternary-bonsai-2-27b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2522.3 [低][検証] `hf-ternary-bonsai-2-27b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2522.3.1 [低][テスト] `hf-ternary-bonsai-2-27b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2522.3.2 [低][CI] `hf-ternary-bonsai-2-27b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2523 [低][カタログ][検証] カタログモデル `hf-youri-7b-chat`（rinna youri 7B chat）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
  - [ ] T2523.1 [低][カタログ] `hf-youri-7b-chat` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2523.1.1 [低][検証] `hf-youri-7b-chat` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2523.1.2 [低][ライセンス] `hf-youri-7b-chat` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2523.2 [低][カタログ] `hf-youri-7b-chat` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2523.2.1 [低][Python] `hf-youri-7b-chat` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2523.2.2 [低][UI] `hf-youri-7b-chat` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2523.3 [低][検証] `hf-youri-7b-chat` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2523.3.1 [低][テスト] `hf-youri-7b-chat` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2523.3.2 [低][CI] `hf-youri-7b-chat` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2524 [低][カタログ][検証] カタログモデル `hf-elyza-japanese-llama-2-7b-instruct` / `hf-elyza-japanese-llama-2-7b-fast-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2524.1 [低][カタログ] `hf-elyza-japanese-llama-2-7b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2524.1.1 [低][検証] `hf-elyza-japanese-llama-2-7b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2524.1.2 [低][ライセンス] `hf-elyza-japanese-llama-2-7b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2524.2 [低][カタログ] `hf-elyza-japanese-llama-2-7b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2524.2.1 [低][Python] `hf-elyza-japanese-llama-2-7b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2524.2.2 [低][UI] `hf-elyza-japanese-llama-2-7b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2524.3 [低][検証] `hf-elyza-japanese-llama-2-7b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2524.3.1 [低][テスト] `hf-elyza-japanese-llama-2-7b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2524.3.2 [低][CI] `hf-elyza-japanese-llama-2-7b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2525 [低][カタログ][検証] カタログモデル `hf-calm2-7b-chat` / `hf-underdog-saluki-27b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2525.1 [低][カタログ] `hf-calm2-7b-chat` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2525.1.1 [低][検証] `hf-calm2-7b-chat` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2525.1.2 [低][ライセンス] `hf-calm2-7b-chat` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2525.2 [低][カタログ] `hf-calm2-7b-chat` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2525.2.1 [低][Python] `hf-calm2-7b-chat` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2525.2.2 [低][UI] `hf-calm2-7b-chat` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2525.3 [低][検証] `hf-calm2-7b-chat` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2525.3.1 [低][テスト] `hf-calm2-7b-chat` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2525.3.2 [低][CI] `hf-calm2-7b-chat` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2526 [低][カタログ][検証] カタログモデル `hf-underdog-saluki-27b` / `hf-evollm-jp-a-v1-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2526.1 [低][カタログ] `hf-underdog-saluki-27b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2526.1.1 [低][検証] `hf-underdog-saluki-27b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2526.1.2 [低][ライセンス] `hf-underdog-saluki-27b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2526.2 [低][カタログ] `hf-underdog-saluki-27b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2526.2.1 [低][Python] `hf-underdog-saluki-27b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2526.2.2 [低][UI] `hf-underdog-saluki-27b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2526.3 [低][検証] `hf-underdog-saluki-27b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2526.3.1 [低][テスト] `hf-underdog-saluki-27b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2526.3.2 [低][CI] `hf-underdog-saluki-27b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2527 [低][カタログ][検証] カタログモデル `hf-evollm-jp-v1-7b` / `hf-arrowpro-7b-kujira` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2527.1 [低][カタログ] `hf-evollm-jp-v1-7b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2527.1.1 [低][検証] `hf-evollm-jp-v1-7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2527.1.2 [低][ライセンス] `hf-evollm-jp-v1-7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2527.2 [低][カタログ] `hf-evollm-jp-v1-7b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2527.2.1 [低][Python] `hf-evollm-jp-v1-7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2527.2.2 [低][UI] `hf-evollm-jp-v1-7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2527.3 [低][検証] `hf-evollm-jp-v1-7b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2527.3.1 [低][テスト] `hf-evollm-jp-v1-7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2527.3.2 [低][CI] `hf-evollm-jp-v1-7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2528 [低][カタログ][検証] カタログモデル `hf-vecteus-v1` / `hf-umievo-gleipnir-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2528.1 [低][カタログ] `hf-vecteus-v1` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2528.1.1 [低][検証] `hf-vecteus-v1` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2528.1.2 [低][ライセンス] `hf-vecteus-v1` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2528.2 [低][カタログ] `hf-vecteus-v1` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2528.2.1 [低][Python] `hf-vecteus-v1` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2528.2.2 [低][UI] `hf-vecteus-v1` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2528.3 [低][検証] `hf-vecteus-v1` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2528.3.1 [低][テスト] `hf-vecteus-v1` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2528.3.2 [低][CI] `hf-vecteus-v1` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2529 [低][カタログ][検証] カタログモデル `hf-japanese-stablelm-instruct-gamma-7b` / `hf-japanese-stablelm-base-gamma-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2529.1 [低][カタログ] `hf-japanese-stablelm-instruct-gamma-7b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2529.1.1 [低][検証] `hf-japanese-stablelm-instruct-gamma-7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2529.1.2 [低][ライセンス] `hf-japanese-stablelm-instruct-gamma-7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2529.2 [低][カタログ] `hf-japanese-stablelm-instruct-gamma-7b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2529.2.1 [低][Python] `hf-japanese-stablelm-instruct-gamma-7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2529.2.2 [低][UI] `hf-japanese-stablelm-instruct-gamma-7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2529.3 [低][検証] `hf-japanese-stablelm-instruct-gamma-7b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2529.3.1 [低][テスト] `hf-japanese-stablelm-instruct-gamma-7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2529.3.2 [低][CI] `hf-japanese-stablelm-instruct-gamma-7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2530 [低][カタログ][検証] カタログモデル `hf-sarashina2-7b` / `hf-llm-jp-3-7.2b-instruct3` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2530.1 [低][カタログ] `hf-sarashina2-7b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2530.1.1 [低][検証] `hf-sarashina2-7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2530.1.2 [低][ライセンス] `hf-sarashina2-7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2530.2 [低][カタログ] `hf-sarashina2-7b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2530.2.1 [低][Python] `hf-sarashina2-7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2530.2.2 [低][UI] `hf-sarashina2-7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2530.3 [低][検証] `hf-sarashina2-7b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2530.3.1 [低][テスト] `hf-sarashina2-7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2530.3.2 [低][CI] `hf-sarashina2-7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2531 [低][カタログ][検証] カタログモデル `hf-oumuamua-7b-instruct-v2` / `hf-swallow-ms-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2531.1 [低][カタログ] `hf-oumuamua-7b-instruct-v2` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2531.1.1 [低][検証] `hf-oumuamua-7b-instruct-v2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2531.1.2 [低][ライセンス] `hf-oumuamua-7b-instruct-v2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2531.2 [低][カタログ] `hf-oumuamua-7b-instruct-v2` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2531.2.1 [低][Python] `hf-oumuamua-7b-instruct-v2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2531.2.2 [低][UI] `hf-oumuamua-7b-instruct-v2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2531.3 [低][検証] `hf-oumuamua-7b-instruct-v2` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2531.3.1 [低][テスト] `hf-oumuamua-7b-instruct-v2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2531.3.2 [低][CI] `hf-oumuamua-7b-instruct-v2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2532 [低][カタログ][検証] カタログモデル `hf-rakutenai-7b-chat` / `hf-rakutenai-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2532.1 [低][カタログ] `hf-rakutenai-7b-chat` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2532.1.1 [低][検証] `hf-rakutenai-7b-chat` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2532.1.2 [低][ライセンス] `hf-rakutenai-7b-chat` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2532.2 [低][カタログ] `hf-rakutenai-7b-chat` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2532.2.1 [低][Python] `hf-rakutenai-7b-chat` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2532.2.2 [低][UI] `hf-rakutenai-7b-chat` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2532.3 [低][検証] `hf-rakutenai-7b-chat` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2532.3.1 [低][テスト] `hf-rakutenai-7b-chat` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2532.3.2 [低][CI] `hf-rakutenai-7b-chat` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2533 [低][カタログ][検証] カタログモデル `hf-rakutenai-7b` / `hf-cat-translate-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2533.1 [低][カタログ] `hf-rakutenai-7b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2533.1.1 [低][検証] `hf-rakutenai-7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2533.1.2 [低][ライセンス] `hf-rakutenai-7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2533.2 [低][カタログ] `hf-rakutenai-7b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2533.2.1 [低][Python] `hf-rakutenai-7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2533.2.2 [低][UI] `hf-rakutenai-7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2533.3 [低][検証] `hf-rakutenai-7b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2533.3.1 [低][テスト] `hf-rakutenai-7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2533.3.2 [低][CI] `hf-rakutenai-7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2534 [低][カタログ][検証] カタログモデル `hf-tanuki-8b-dpo-v1.0` / `hf-qwen2.5-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2534.1 [低][カタログ] `hf-tanuki-8b-dpo-v1.0` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2534.1.1 [低][検証] `hf-tanuki-8b-dpo-v1.0` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2534.1.2 [低][ライセンス] `hf-tanuki-8b-dpo-v1.0` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2534.2 [低][カタログ] `hf-tanuki-8b-dpo-v1.0` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2534.2.1 [低][Python] `hf-tanuki-8b-dpo-v1.0` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2534.2.2 [低][UI] `hf-tanuki-8b-dpo-v1.0` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2534.3 [低][検証] `hf-tanuki-8b-dpo-v1.0` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2534.3.1 [低][テスト] `hf-tanuki-8b-dpo-v1.0` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2534.3.2 [低][CI] `hf-tanuki-8b-dpo-v1.0` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2535 [低][カタログ][検証] カタログモデル `hf-elyza-shortcut-1.0-qwen-7b` / `hf-deepseek-r1-qwen-7b-japanese` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2535.1 [低][カタログ] `hf-elyza-shortcut-1.0-qwen-7b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2535.1.1 [低][検証] `hf-elyza-shortcut-1.0-qwen-7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2535.1.2 [低][ライセンス] `hf-elyza-shortcut-1.0-qwen-7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2535.2 [低][カタログ] `hf-elyza-shortcut-1.0-qwen-7b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2535.2.1 [低][Python] `hf-elyza-shortcut-1.0-qwen-7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2535.2.2 [低][UI] `hf-elyza-shortcut-1.0-qwen-7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2535.3 [低][検証] `hf-elyza-shortcut-1.0-qwen-7b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2535.3.1 [低][テスト] `hf-elyza-shortcut-1.0-qwen-7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2535.3.2 [低][CI] `hf-elyza-shortcut-1.0-qwen-7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2536 [低][カタログ][検証] カタログモデル `hf-abeja-qwen2.5-7b-japanese` / `hf-llama-3-youko-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2536.1 [低][カタログ] `hf-abeja-qwen2.5-7b-japanese` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2536.1.1 [低][検証] `hf-abeja-qwen2.5-7b-japanese` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2536.1.2 [低][ライセンス] `hf-abeja-qwen2.5-7b-japanese` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2536.2 [低][カタログ] `hf-abeja-qwen2.5-7b-japanese` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2536.2.1 [低][Python] `hf-abeja-qwen2.5-7b-japanese` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2536.2.2 [低][UI] `hf-abeja-qwen2.5-7b-japanese` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2536.3 [低][検証] `hf-abeja-qwen2.5-7b-japanese` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2536.3.1 [低][テスト] `hf-abeja-qwen2.5-7b-japanese` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2536.3.2 [低][CI] `hf-abeja-qwen2.5-7b-japanese` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2537 [低][カタログ][検証] カタログモデル `hf-llama-3-youko-8b` / `hf-arrowcanaria-llama-8b-rl` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2537.1 [低][カタログ] `hf-llama-3-youko-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2537.1.1 [低][検証] `hf-llama-3-youko-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2537.1.2 [低][ライセンス] `hf-llama-3-youko-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2537.2 [低][カタログ] `hf-llama-3-youko-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2537.2.1 [低][Python] `hf-llama-3-youko-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2537.2.2 [低][UI] `hf-llama-3-youko-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2537.3 [低][検証] `hf-llama-3-youko-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2537.3.1 [低][テスト] `hf-llama-3-youko-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2537.3.2 [低][CI] `hf-llama-3-youko-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2538 [低][カタログ][検証] カタログモデル `hf-llama-3-karamaru-v1` / `hf-llama-3.1-swallow-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2538.1 [低][カタログ] `hf-llama-3-karamaru-v1` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2538.1.1 [低][検証] `hf-llama-3-karamaru-v1` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2538.1.2 [低][ライセンス] `hf-llama-3-karamaru-v1` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2538.2 [低][カタログ] `hf-llama-3-karamaru-v1` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2538.2.1 [低][Python] `hf-llama-3-karamaru-v1` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2538.2.2 [低][UI] `hf-llama-3-karamaru-v1` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2538.3 [低][検証] `hf-llama-3-karamaru-v1` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2538.3.1 [低][テスト] `hf-llama-3-karamaru-v1` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2538.3.2 [低][CI] `hf-llama-3-karamaru-v1` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2539 [低][カタログ][検証] カタログモデル `hf-llama-3-elyza-jp-8b` / `hf-plamo-3-nict-8b-base` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2539.1 [低][カタログ] `hf-llama-3-elyza-jp-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2539.1.1 [低][検証] `hf-llama-3-elyza-jp-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2539.1.2 [低][ライセンス] `hf-llama-3-elyza-jp-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2539.2 [低][カタログ] `hf-llama-3-elyza-jp-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2539.2.1 [低][Python] `hf-llama-3-elyza-jp-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2539.2.2 [低][UI] `hf-llama-3-elyza-jp-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2539.3 [低][検証] `hf-llama-3-elyza-jp-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2539.3.1 [低][テスト] `hf-llama-3-elyza-jp-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2539.3.2 [低][CI] `hf-llama-3-elyza-jp-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2540 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-qwen3-8b` / `hf-qwen3-ezo-8b-beta-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2540.1 [低][カタログ] `hf-shisa-v2.1-qwen3-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2540.1.1 [低][検証] `hf-shisa-v2.1-qwen3-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2540.1.2 [低][ライセンス] `hf-shisa-v2.1-qwen3-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2540.2 [低][カタログ] `hf-shisa-v2.1-qwen3-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2540.2.1 [低][Python] `hf-shisa-v2.1-qwen3-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2540.2.2 [低][UI] `hf-shisa-v2.1-qwen3-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2540.3 [低][検証] `hf-shisa-v2.1-qwen3-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2540.3.1 [低][テスト] `hf-shisa-v2.1-qwen3-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2540.3.2 [低][CI] `hf-shisa-v2.1-qwen3-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2541 [低][カタログ][検証] カタログモデル `hf-qwen3-ezo-8b-beta` / `hf-qwen3-8b-rp-v0.1` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2541.1 [低][カタログ] `hf-qwen3-ezo-8b-beta` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2541.1.1 [低][検証] `hf-qwen3-ezo-8b-beta` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2541.1.2 [低][ライセンス] `hf-qwen3-ezo-8b-beta` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2541.2 [低][カタログ] `hf-qwen3-ezo-8b-beta` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2541.2.1 [低][Python] `hf-qwen3-ezo-8b-beta` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2541.2.2 [低][UI] `hf-qwen3-ezo-8b-beta` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2541.3 [低][検証] `hf-qwen3-ezo-8b-beta` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2541.3.1 [低][テスト] `hf-qwen3-ezo-8b-beta` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2541.3.2 [低][CI] `hf-qwen3-ezo-8b-beta` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2542 [低][カタログ][検証] カタログモデル `hf-cat-thinking-8b` / `hf-qwen3-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2542.1 [低][カタログ] `hf-cat-thinking-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2542.1.1 [低][検証] `hf-cat-thinking-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2542.1.2 [低][ライセンス] `hf-cat-thinking-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2542.2 [低][カタログ] `hf-cat-thinking-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2542.2.1 [低][Python] `hf-cat-thinking-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2542.2.2 [低][UI] `hf-cat-thinking-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2542.3 [低][検証] `hf-cat-thinking-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2542.3.1 [低][テスト] `hf-cat-thinking-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2542.3.2 [低][CI] `hf-cat-thinking-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2543 [低][カタログ][検証] カタログモデル `hf-qwen3-8b` / `hf-qwen3-swallow-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2543.1 [低][カタログ] `hf-qwen3-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2543.1.1 [低][検証] `hf-qwen3-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2543.1.2 [低][ライセンス] `hf-qwen3-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2543.2 [低][カタログ] `hf-qwen3-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2543.2.1 [低][Python] `hf-qwen3-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2543.2.2 [低][UI] `hf-qwen3-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2543.3 [低][検証] `hf-qwen3-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2543.3.1 [低][テスト] `hf-qwen3-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2543.3.2 [低][CI] `hf-qwen3-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2544 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b` / `hf-qwen3-swallow-8b-sft-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2544.1 [低][カタログ] `hf-qwen3-swallow-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2544.1.1 [低][検証] `hf-qwen3-swallow-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2544.1.2 [低][ライセンス] `hf-qwen3-swallow-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2544.2 [低][カタログ] `hf-qwen3-swallow-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2544.2.1 [低][Python] `hf-qwen3-swallow-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2544.2.2 [低][UI] `hf-qwen3-swallow-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2544.3 [低][検証] `hf-qwen3-swallow-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2544.3.1 [低][テスト] `hf-qwen3-swallow-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2544.3.2 [低][CI] `hf-qwen3-swallow-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2545 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b-sft` / `hf-qwen3-swallow-8b-cpt-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2545.1 [低][カタログ] `hf-qwen3-swallow-8b-sft` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2545.1.1 [低][検証] `hf-qwen3-swallow-8b-sft` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2545.1.2 [低][ライセンス] `hf-qwen3-swallow-8b-sft` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2545.2 [低][カタログ] `hf-qwen3-swallow-8b-sft` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2545.2.1 [低][Python] `hf-qwen3-swallow-8b-sft` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2545.2.2 [低][UI] `hf-qwen3-swallow-8b-sft` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2545.3 [低][検証] `hf-qwen3-swallow-8b-sft` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2545.3.1 [低][テスト] `hf-qwen3-swallow-8b-sft` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2545.3.2 [低][CI] `hf-qwen3-swallow-8b-sft` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2546 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b-cpt` / `hf-medical-qwen3-swallow-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2546.1 [低][カタログ] `hf-qwen3-swallow-8b-cpt` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2546.1.1 [低][検証] `hf-qwen3-swallow-8b-cpt` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2546.1.2 [低][ライセンス] `hf-qwen3-swallow-8b-cpt` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2546.2 [低][カタログ] `hf-qwen3-swallow-8b-cpt` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2546.2.1 [低][Python] `hf-qwen3-swallow-8b-cpt` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2546.2.2 [低][UI] `hf-qwen3-swallow-8b-cpt` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2546.3 [低][検証] `hf-qwen3-swallow-8b-cpt` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2546.3.1 [低][テスト] `hf-qwen3-swallow-8b-cpt` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2546.3.2 [低][CI] `hf-qwen3-swallow-8b-cpt` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2547 [低][カタログ][検証] カタログモデル `hf-medical-qwen3-swallow-8b` / `hf-qwen3.5-27b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2547.1 [低][カタログ] `hf-medical-qwen3-swallow-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2547.1.1 [低][検証] `hf-medical-qwen3-swallow-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2547.1.2 [低][ライセンス] `hf-medical-qwen3-swallow-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2547.2 [低][カタログ] `hf-medical-qwen3-swallow-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2547.2.1 [低][Python] `hf-medical-qwen3-swallow-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2547.2.2 [低][UI] `hf-medical-qwen3-swallow-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2547.3 [低][検証] `hf-medical-qwen3-swallow-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2547.3.1 [低][テスト] `hf-medical-qwen3-swallow-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2547.3.2 [低][CI] `hf-medical-qwen3-swallow-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2548 [低][カタログ][検証] カタログモデル `hf-lumi-v2-llm-jp-4-8b` / `hf-llm-jp-4-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2548.1 [低][カタログ] `hf-lumi-v2-llm-jp-4-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2548.1.1 [低][検証] `hf-lumi-v2-llm-jp-4-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2548.1.2 [低][ライセンス] `hf-lumi-v2-llm-jp-4-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2548.2 [低][カタログ] `hf-lumi-v2-llm-jp-4-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2548.2.1 [低][Python] `hf-lumi-v2-llm-jp-4-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2548.2.2 [低][UI] `hf-lumi-v2-llm-jp-4-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2548.3 [低][検証] `hf-lumi-v2-llm-jp-4-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2548.3.1 [低][テスト] `hf-lumi-v2-llm-jp-4-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2548.3.2 [低][CI] `hf-lumi-v2-llm-jp-4-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2549 [低][カタログ][検証] カタログモデル `hf-llm-jp-4-8b-thinking` / `hf-granite-4.2-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2549.1 [低][カタログ] `hf-llm-jp-4-8b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2549.1.1 [低][検証] `hf-llm-jp-4-8b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2549.1.2 [低][ライセンス] `hf-llm-jp-4-8b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2549.2 [低][カタログ] `hf-llm-jp-4-8b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2549.2.1 [低][Python] `hf-llm-jp-4-8b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2549.2.2 [低][UI] `hf-llm-jp-4-8b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2549.3 [低][検証] `hf-llm-jp-4-8b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2549.3.1 [低][テスト] `hf-llm-jp-4-8b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2549.3.2 [低][CI] `hf-llm-jp-4-8b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2550 [低][カタログ][検証] カタログモデル `hf-granite-4.2-8b` / `hf-qwen3.5-9b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2550.1 [低][カタログ] `hf-granite-4.2-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2550.1.1 [低][検証] `hf-granite-4.2-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2550.1.2 [低][ライセンス] `hf-granite-4.2-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2550.2 [低][カタログ] `hf-granite-4.2-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2550.2.1 [低][Python] `hf-granite-4.2-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2550.2.2 [低][UI] `hf-granite-4.2-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2550.3 [低][検証] `hf-granite-4.2-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2550.3.1 [低][テスト] `hf-granite-4.2-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2550.3.2 [低][CI] `hf-granite-4.2-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2551 [低][カタログ][検証] カタログモデル `hf-qwen3.5-9b` / `hf-neohorse-1-9b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2551.1 [低][カタログ] `hf-qwen3.5-9b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2551.1.1 [低][検証] `hf-qwen3.5-9b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2551.1.2 [低][ライセンス] `hf-qwen3.5-9b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2551.2 [低][カタログ] `hf-qwen3.5-9b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2551.2.1 [低][Python] `hf-qwen3.5-9b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2551.2.2 [低][UI] `hf-qwen3.5-9b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2551.3 [低][検証] `hf-qwen3.5-9b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2551.3.1 [低][テスト] `hf-qwen3.5-9b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2551.3.2 [低][CI] `hf-qwen3.5-9b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2552 [低][カタログ][検証] カタログモデル `hf-neohorse-1-9b` / `hf-llm-jp-3.1-13b-instruct4` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2552.1 [低][カタログ] `hf-neohorse-1-9b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2552.1.1 [低][検証] `hf-neohorse-1-9b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2552.1.2 [低][ライセンス] `hf-neohorse-1-9b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2552.2 [低][カタログ] `hf-neohorse-1-9b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2552.2.1 [低][Python] `hf-neohorse-1-9b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2552.2.2 [低][UI] `hf-neohorse-1-9b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2552.3 [低][検証] `hf-neohorse-1-9b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2552.3.1 [低][テスト] `hf-neohorse-1-9b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2552.3.2 [低][CI] `hf-neohorse-1-9b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2553 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-unphi4-14b` / `hf-deepseek-r1-qwen-14b-japanese` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2553.1 [低][カタログ] `hf-shisa-v2.1-unphi4-14b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2553.1.1 [低][検証] `hf-shisa-v2.1-unphi4-14b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2553.1.2 [低][ライセンス] `hf-shisa-v2.1-unphi4-14b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2553.2 [低][カタログ] `hf-shisa-v2.1-unphi4-14b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2553.2.1 [低][Python] `hf-shisa-v2.1-unphi4-14b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2553.2.2 [低][UI] `hf-shisa-v2.1-unphi4-14b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2553.3 [低][検証] `hf-shisa-v2.1-unphi4-14b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2553.3.1 [低][テスト] `hf-shisa-v2.1-unphi4-14b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2553.3.2 [低][CI] `hf-shisa-v2.1-unphi4-14b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2554 [低][カタログ][検証] カタログモデル `hf-abeja-qwen3-14b-agentic-thinking` / `hf-abeja-qwen3-14b-agentic` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2554.1 [低][カタログ] `hf-abeja-qwen3-14b-agentic-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2554.1.1 [低][検証] `hf-abeja-qwen3-14b-agentic-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2554.1.2 [低][ライセンス] `hf-abeja-qwen3-14b-agentic-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2554.2 [低][カタログ] `hf-abeja-qwen3-14b-agentic-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2554.2.1 [低][Python] `hf-abeja-qwen3-14b-agentic-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2554.2.2 [低][UI] `hf-abeja-qwen3-14b-agentic-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2554.3 [低][検証] `hf-abeja-qwen3-14b-agentic-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2554.3.1 [低][テスト] `hf-abeja-qwen3-14b-agentic-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2554.3.2 [低][CI] `hf-abeja-qwen3-14b-agentic-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2555 [低][カタログ][検証] カタログモデル `hf-qwen3-14b-thinking` / `hf-qwen3-14b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2555.1 [低][カタログ] `hf-qwen3-14b-thinking` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2555.1.1 [低][検証] `hf-qwen3-14b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2555.1.2 [低][ライセンス] `hf-qwen3-14b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2555.2 [低][カタログ] `hf-qwen3-14b-thinking` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2555.2.1 [低][Python] `hf-qwen3-14b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2555.2.2 [低][UI] `hf-qwen3-14b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2555.3 [低][検証] `hf-qwen3-14b-thinking` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2555.3.1 [低][テスト] `hf-qwen3-14b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2555.3.2 [低][CI] `hf-qwen3-14b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2556 [低][カタログ][検証] カタログモデル `hf-gemma-3-27b-q2` / `hf-qwen3.5-35b-a3b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2556.1 [低][カタログ] `hf-gemma-3-27b-q2` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2556.1.1 [低][検証] `hf-gemma-3-27b-q2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2556.1.2 [低][ライセンス] `hf-gemma-3-27b-q2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2556.2 [低][カタログ] `hf-gemma-3-27b-q2` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2556.2.1 [低][Python] `hf-gemma-3-27b-q2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2556.2.2 [低][UI] `hf-gemma-3-27b-q2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2556.3 [低][検証] `hf-gemma-3-27b-q2` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2556.3.1 [低][テスト] `hf-gemma-3-27b-q2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2556.3.2 [低][CI] `hf-gemma-3-27b-q2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2557 [低][カタログ][検証] カタログモデル `hf-qwen3-30b-a3b-q2` / `hf-qwen4-35b-a3b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2557.1 [低][カタログ] `hf-qwen3-30b-a3b-q2` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2557.1.1 [低][検証] `hf-qwen3-30b-a3b-q2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2557.1.2 [低][ライセンス] `hf-qwen3-30b-a3b-q2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2557.2 [低][カタログ] `hf-qwen3-30b-a3b-q2` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2557.2.1 [低][Python] `hf-qwen3-30b-a3b-q2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2557.2.2 [低][UI] `hf-qwen3-30b-a3b-q2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2557.3 [低][検証] `hf-qwen3-30b-a3b-q2` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2557.3.1 [低][テスト] `hf-qwen3-30b-a3b-q2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2557.3.2 [低][CI] `hf-qwen3-30b-a3b-q2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2558 [低][カタログ][検証] カタログモデル `hf-gemma-3-12b` / `hf-qwen3-32b-q2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2558.1 [低][カタログ] `hf-gemma-3-12b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2558.1.1 [低][検証] `hf-gemma-3-12b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2558.1.2 [低][ライセンス] `hf-gemma-3-12b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2558.2 [低][カタログ] `hf-gemma-3-12b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2558.2.1 [低][Python] `hf-gemma-3-12b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2558.2.2 [低][UI] `hf-gemma-3-12b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2558.3 [低][検証] `hf-gemma-3-12b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2558.3.1 [低][テスト] `hf-gemma-3-12b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2558.3.2 [低][CI] `hf-gemma-3-12b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2559 [低][カタログ][検証] カタログモデル `hf-mistral-nemo-japanese-instruct-2408` / `hf-shisa-v2-mistral-nemo-12b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2559.1 [低][カタログ] `hf-mistral-nemo-japanese-instruct-2408` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2559.1.1 [低][検証] `hf-mistral-nemo-japanese-instruct-2408` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2559.1.2 [低][ライセンス] `hf-mistral-nemo-japanese-instruct-2408` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2559.2 [低][カタログ] `hf-mistral-nemo-japanese-instruct-2408` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2559.2.1 [低][Python] `hf-mistral-nemo-japanese-instruct-2408` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2559.2.2 [低][UI] `hf-mistral-nemo-japanese-instruct-2408` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2559.3 [低][検証] `hf-mistral-nemo-japanese-instruct-2408` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2559.3.1 [低][テスト] `hf-mistral-nemo-japanese-instruct-2408` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2559.3.2 [低][CI] `hf-mistral-nemo-japanese-instruct-2408` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2560 [低][カタログ][検証] カタログモデル `hf-pythia-14m` / `hf-pythia-70m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2560.1 [低][カタログ] `hf-pythia-14m` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2560.1.1 [低][検証] `hf-pythia-14m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2560.1.2 [低][ライセンス] `hf-pythia-14m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2560.2 [低][カタログ] `hf-pythia-14m` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2560.2.1 [低][Python] `hf-pythia-14m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2560.2.2 [低][UI] `hf-pythia-14m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2560.3 [低][検証] `hf-pythia-14m` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2560.3.1 [低][テスト] `hf-pythia-14m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2560.3.2 [低][CI] `hf-pythia-14m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2561 [低][カタログ][検証] カタログモデル `hf-distilgpt2` / `hf-gpt2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2561.1 [低][カタログ] `hf-distilgpt2` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2561.1.1 [低][検証] `hf-distilgpt2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2561.1.2 [低][ライセンス] `hf-distilgpt2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2561.2 [低][カタログ] `hf-distilgpt2` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2561.2.1 [低][Python] `hf-distilgpt2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2561.2.2 [低][UI] `hf-distilgpt2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2561.3 [低][検証] `hf-distilgpt2` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2561.3.1 [低][テスト] `hf-distilgpt2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2561.3.2 [低][CI] `hf-distilgpt2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2562 [低][カタログ][検証] カタログモデル `hf-smollm2-135m-instruct` / `hf-smollm2-135m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2562.1 [低][カタログ] `hf-smollm2-135m-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2562.1.1 [低][検証] `hf-smollm2-135m-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2562.1.2 [低][ライセンス] `hf-smollm2-135m-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2562.2 [低][カタログ] `hf-smollm2-135m-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2562.2.1 [低][Python] `hf-smollm2-135m-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2562.2.2 [低][UI] `hf-smollm2-135m-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2562.3 [低][検証] `hf-smollm2-135m-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2562.3.1 [低][テスト] `hf-smollm2-135m-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2562.3.2 [低][CI] `hf-smollm2-135m-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2563 [低][カタログ][検証] カタログモデル `hf-pythia-160m` / `hf-bonsai-1.7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2563.1 [低][カタログ] `hf-pythia-160m` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2563.1.1 [低][検証] `hf-pythia-160m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2563.1.2 [低][ライセンス] `hf-pythia-160m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2563.2 [低][カタログ] `hf-pythia-160m` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2563.2.1 [低][Python] `hf-pythia-160m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2563.2.2 [低][UI] `hf-pythia-160m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2563.3 [低][検証] `hf-pythia-160m` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2563.3.1 [低][テスト] `hf-pythia-160m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2563.3.2 [低][CI] `hf-pythia-160m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2564 [低][カタログ][検証] カタログモデル `hf-gpt2-medium` / `hf-smollm2-360m-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2564.1 [低][カタログ] `hf-gpt2-medium` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2564.1.1 [低][検証] `hf-gpt2-medium` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2564.1.2 [低][ライセンス] `hf-gpt2-medium` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2564.2 [低][カタログ] `hf-gpt2-medium` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2564.2.1 [低][Python] `hf-gpt2-medium` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2564.2.2 [低][UI] `hf-gpt2-medium` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2564.3 [低][検証] `hf-gpt2-medium` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2564.3.1 [低][テスト] `hf-gpt2-medium` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2564.3.2 [低][CI] `hf-gpt2-medium` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2565 [低][カタログ][検証] カタログモデル `hf-smollm2-360m` / `hf-pythia-410m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2565.1 [低][カタログ] `hf-smollm2-360m` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2565.1.1 [低][検証] `hf-smollm2-360m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2565.1.2 [低][ライセンス] `hf-smollm2-360m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2565.2 [低][カタログ] `hf-smollm2-360m` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2565.2.1 [低][Python] `hf-smollm2-360m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2565.2.2 [低][UI] `hf-smollm2-360m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2565.3 [低][検証] `hf-smollm2-360m` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2565.3.1 [低][テスト] `hf-smollm2-360m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2565.3.2 [低][CI] `hf-smollm2-360m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2566 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-0.5b-instruct` / `hf-gpt2-large` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2566.1 [低][カタログ] `hf-qwen2.5-coder-0.5b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2566.1.1 [低][検証] `hf-qwen2.5-coder-0.5b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2566.1.2 [低][ライセンス] `hf-qwen2.5-coder-0.5b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2566.2 [低][カタログ] `hf-qwen2.5-coder-0.5b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2566.2.1 [低][Python] `hf-qwen2.5-coder-0.5b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2566.2.2 [低][UI] `hf-qwen2.5-coder-0.5b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2566.3 [低][検証] `hf-qwen2.5-coder-0.5b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2566.3.1 [低][テスト] `hf-qwen2.5-coder-0.5b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2566.3.2 [低][CI] `hf-qwen2.5-coder-0.5b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2567 [低][カタログ][検証] カタログモデル `hf-bitnet-b1.58-2b-4t` / `hf-pythia-1b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2567.1 [低][カタログ] `hf-bitnet-b1.58-2b-4t` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2567.1.1 [低][検証] `hf-bitnet-b1.58-2b-4t` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2567.1.2 [低][ライセンス] `hf-bitnet-b1.58-2b-4t` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2567.2 [低][カタログ] `hf-bitnet-b1.58-2b-4t` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2567.2.1 [低][Python] `hf-bitnet-b1.58-2b-4t` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2567.2.2 [低][UI] `hf-bitnet-b1.58-2b-4t` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2567.3 [低][検証] `hf-bitnet-b1.58-2b-4t` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2567.3.1 [低][テスト] `hf-bitnet-b1.58-2b-4t` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2567.3.2 [低][CI] `hf-bitnet-b1.58-2b-4t` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2568 [低][カタログ][検証] カタログモデル `hf-tinyllama-1.1b-chat` / `hf-minicpm5-1b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2568.1 [低][カタログ] `hf-tinyllama-1.1b-chat` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2568.1.1 [低][検証] `hf-tinyllama-1.1b-chat` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2568.1.2 [低][ライセンス] `hf-tinyllama-1.1b-chat` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2568.2 [低][カタログ] `hf-tinyllama-1.1b-chat` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2568.2.1 [低][Python] `hf-tinyllama-1.1b-chat` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2568.2.2 [低][UI] `hf-tinyllama-1.1b-chat` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2568.3 [低][検証] `hf-tinyllama-1.1b-chat` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2568.3.1 [低][テスト] `hf-tinyllama-1.1b-chat` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2568.3.2 [低][CI] `hf-tinyllama-1.1b-chat` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2569 [低][カタログ][検証] カタログモデル `hf-minicpm5-1b` / `hf-llama-3.2-1b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2569.1 [低][カタログ] `hf-minicpm5-1b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2569.1.1 [低][検証] `hf-minicpm5-1b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2569.1.2 [低][ライセンス] `hf-minicpm5-1b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2569.2 [低][カタログ] `hf-minicpm5-1b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2569.2.1 [低][Python] `hf-minicpm5-1b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2569.2.2 [低][UI] `hf-minicpm5-1b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2569.3 [低][検証] `hf-minicpm5-1b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2569.3.1 [低][テスト] `hf-minicpm5-1b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2569.3.2 [低][CI] `hf-minicpm5-1b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2570 [低][カタログ][検証] カタログモデル `hf-pythia-1.4b` / `hf-qwen2.5-coder-1.5b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2570.1 [低][カタログ] `hf-pythia-1.4b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2570.1.1 [低][検証] `hf-pythia-1.4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2570.1.2 [低][ライセンス] `hf-pythia-1.4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2570.2 [低][カタログ] `hf-pythia-1.4b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2570.2.1 [低][Python] `hf-pythia-1.4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2570.2.2 [低][UI] `hf-pythia-1.4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2570.3 [低][検証] `hf-pythia-1.4b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2570.3.1 [低][テスト] `hf-pythia-1.4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2570.3.2 [低][CI] `hf-pythia-1.4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2571 [低][カタログ][検証] カタログモデル `hf-gpt2-xl` / `hf-smollm2-1.7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2571.1 [低][カタログ] `hf-gpt2-xl` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2571.1.1 [低][検証] `hf-gpt2-xl` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2571.1.2 [低][ライセンス] `hf-gpt2-xl` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2571.2 [低][カタログ] `hf-gpt2-xl` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2571.2.1 [低][Python] `hf-gpt2-xl` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2571.2.2 [低][UI] `hf-gpt2-xl` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2571.3 [低][検証] `hf-gpt2-xl` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2571.3.1 [低][テスト] `hf-gpt2-xl` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2571.3.2 [低][CI] `hf-gpt2-xl` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2572 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-qwen-1.5b` / `hf-minicpm5-2b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2572.1 [低][カタログ] `hf-deepseek-r1-qwen-1.5b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2572.1.1 [低][検証] `hf-deepseek-r1-qwen-1.5b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2572.1.2 [低][ライセンス] `hf-deepseek-r1-qwen-1.5b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2572.2 [低][カタログ] `hf-deepseek-r1-qwen-1.5b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2572.2.1 [低][Python] `hf-deepseek-r1-qwen-1.5b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2572.2.2 [低][UI] `hf-deepseek-r1-qwen-1.5b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2572.3 [低][検証] `hf-deepseek-r1-qwen-1.5b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2572.3.1 [低][テスト] `hf-deepseek-r1-qwen-1.5b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2572.3.2 [低][CI] `hf-deepseek-r1-qwen-1.5b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2573 [低][カタログ][検証] カタログモデル `hf-minicpm5-2b` / `hf-pythia-2.8b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2573.1 [低][カタログ] `hf-minicpm5-2b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2573.1.1 [低][検証] `hf-minicpm5-2b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2573.1.2 [低][ライセンス] `hf-minicpm5-2b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2573.2 [低][カタログ] `hf-minicpm5-2b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2573.2.1 [低][Python] `hf-minicpm5-2b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2573.2.2 [低][UI] `hf-minicpm5-2b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2573.3 [低][検証] `hf-minicpm5-2b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2573.3.1 [低][テスト] `hf-minicpm5-2b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2573.3.2 [低][CI] `hf-minicpm5-2b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2574 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-3b-instruct` / `hf-llama-3.2-3b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2574.1 [低][カタログ] `hf-qwen2.5-coder-3b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2574.1.1 [低][検証] `hf-qwen2.5-coder-3b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2574.1.2 [低][ライセンス] `hf-qwen2.5-coder-3b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2574.2 [低][カタログ] `hf-qwen2.5-coder-3b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2574.2.1 [低][Python] `hf-qwen2.5-coder-3b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2574.2.2 [低][UI] `hf-qwen2.5-coder-3b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2574.3 [低][検証] `hf-qwen2.5-coder-3b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2574.3.1 [低][テスト] `hf-qwen2.5-coder-3b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2574.3.2 [低][CI] `hf-qwen2.5-coder-3b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2575 [低][カタログ][検証] カタログモデル `hf-hermes-3-llama-3.2-3b` / `hf-phi-3-mini-4k-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2575.1 [低][カタログ] `hf-hermes-3-llama-3.2-3b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2575.1.1 [低][検証] `hf-hermes-3-llama-3.2-3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2575.1.2 [低][ライセンス] `hf-hermes-3-llama-3.2-3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2575.2 [低][カタログ] `hf-hermes-3-llama-3.2-3b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2575.2.1 [低][Python] `hf-hermes-3-llama-3.2-3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2575.2.2 [低][UI] `hf-hermes-3-llama-3.2-3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2575.3 [低][検証] `hf-hermes-3-llama-3.2-3b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2575.3.1 [低][テスト] `hf-hermes-3-llama-3.2-3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2575.3.2 [低][CI] `hf-hermes-3-llama-3.2-3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2576 [低][カタログ][検証] カタログモデル `hf-pythia-6.9b` / `hf-mistral-7b-instruct-v0.2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2576.1 [低][カタログ] `hf-pythia-6.9b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2576.1.1 [低][検証] `hf-pythia-6.9b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2576.1.2 [低][ライセンス] `hf-pythia-6.9b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2576.2 [低][カタログ] `hf-pythia-6.9b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2576.2.1 [低][Python] `hf-pythia-6.9b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2576.2.2 [低][UI] `hf-pythia-6.9b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2576.3 [低][検証] `hf-pythia-6.9b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2576.3.1 [低][テスト] `hf-pythia-6.9b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2576.3.2 [低][CI] `hf-pythia-6.9b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2577 [低][カタログ][検証] カタログモデル `hf-zephyr-7b-beta` / `hf-mistral-7b-instruct-v0.3` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2577.1 [低][カタログ] `hf-zephyr-7b-beta` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2577.1.1 [低][検証] `hf-zephyr-7b-beta` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2577.1.2 [低][ライセンス] `hf-zephyr-7b-beta` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2577.2 [低][カタログ] `hf-zephyr-7b-beta` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2577.2.1 [低][Python] `hf-zephyr-7b-beta` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2577.2.2 [低][UI] `hf-zephyr-7b-beta` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2577.3 [低][検証] `hf-zephyr-7b-beta` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2577.3.1 [低][テスト] `hf-zephyr-7b-beta` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2577.3.2 [低][CI] `hf-zephyr-7b-beta` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2578 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-7b-instruct` / `hf-deepseek-r1-qwen-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2578.1 [低][カタログ] `hf-qwen2.5-coder-7b-instruct` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2578.1.1 [低][検証] `hf-qwen2.5-coder-7b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2578.1.2 [低][ライセンス] `hf-qwen2.5-coder-7b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2578.2 [低][カタログ] `hf-qwen2.5-coder-7b-instruct` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2578.2.1 [低][Python] `hf-qwen2.5-coder-7b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2578.2.2 [低][UI] `hf-qwen2.5-coder-7b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2578.3 [低][検証] `hf-qwen2.5-coder-7b-instruct` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2578.3.1 [低][テスト] `hf-qwen2.5-coder-7b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2578.3.2 [低][CI] `hf-qwen2.5-coder-7b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2579 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-llama-8b` / `hf-llama-3.1-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2579.1 [低][カタログ] `hf-deepseek-r1-llama-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2579.1.1 [低][検証] `hf-deepseek-r1-llama-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2579.1.2 [低][ライセンス] `hf-deepseek-r1-llama-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2579.2 [低][カタログ] `hf-deepseek-r1-llama-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2579.2.1 [低][Python] `hf-deepseek-r1-llama-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2579.2.2 [低][UI] `hf-deepseek-r1-llama-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2579.3 [低][検証] `hf-deepseek-r1-llama-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2579.3.1 [低][テスト] `hf-deepseek-r1-llama-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2579.3.2 [低][CI] `hf-deepseek-r1-llama-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2580 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-0528-qwen3-8b` / `hf-gpt-oss-20b-q4` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
  - [ ] T2580.1 [低][カタログ] `hf-deepseek-r1-0528-qwen3-8b` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2580.1.1 [低][検証] `hf-deepseek-r1-0528-qwen3-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2580.1.2 [低][ライセンス] `hf-deepseek-r1-0528-qwen3-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2580.2 [低][カタログ] `hf-deepseek-r1-0528-qwen3-8b` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2580.2.1 [低][Python] `hf-deepseek-r1-0528-qwen3-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2580.2.2 [低][UI] `hf-deepseek-r1-0528-qwen3-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2580.3 [低][検証] `hf-deepseek-r1-0528-qwen3-8b` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2580.3.1 [低][テスト] `hf-deepseek-r1-0528-qwen3-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2580.3.2 [低][CI] `hf-deepseek-r1-0528-qwen3-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2592 [低][カタログ][UI] モデル詳細カード（`ModelDetails.tsx`）でのライセンス全文リンク・パラメータ数・量子化ビット幅・対応機能バッジ表示整理 — 未着手
  - [ ] T2592.1 [低][UI] `ModelDetails.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2592.1.1 [低][モバイル] `ModelDetails.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2592.1.2 [低][a11y] `ModelDetails.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2592.2 [低][UI] `ModelDetails.tsx` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2592.2.1 [低][実装] `ModelDetails.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2592.2.2 [低][i18n] `ModelDetails.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2592.3 [低][検証] `ModelDetails.tsx` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2592.3.1 [低][テスト] `ModelDetails.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2592.3.2 [低][ブラウザ] `ModelDetails.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2593 [低][カタログ][Python] カスタムモデル URL 登録（ユーザー任意 HF / GGUF 追加）のバリデーション・ローカル保存・削除フロー検証 — 未着手
  - [ ] T2593.1 [低][カタログ] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2593.1.1 [低][検証] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2593.1.2 [低][ライセンス] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2593.2 [低][カタログ] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2593.2.1 [低][Python] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2593.2.2 [低][UI] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2593.3 [低][検証] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2593.3.1 [低][テスト] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2593.3.2 [低][CI] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード時）の取得速度・応答品質・モバイル安全性の定期見直し基準策定 — 未着手
  - [ ] T2594.1 [低][カタログ] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2594.1.1 [低][検証] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2594.1.2 [低][ライセンス] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2594.2 [低][カタログ] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2594.2.1 [低][Python] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2594.2.2 [低][UI] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2594.3 [低][検証] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2594.3.1 [低][テスト] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2594.3.2 [低][CI] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2595 [低][カタログ][性能] `catalog/generated/index.json` のキー短縮・不要フィールド分離による転送サイズ 30% 削減検討 — 未着手
  - [ ] T2595.1 [低][カタログ] `catalog/generated/index.json` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2595.1.1 [低][検証] `catalog/generated/index.json` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2595.1.2 [低][ライセンス] `catalog/generated/index.json` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2595.2 [低][カタログ] `catalog/generated/index.json` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2595.2.1 [低][Python] `catalog/generated/index.json` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2595.2.2 [低][UI] `catalog/generated/index.json` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2595.3 [低][検証] `catalog/generated/index.json` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2595.3.1 [低][テスト] `catalog/generated/index.json` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2595.3.2 [低][CI] `catalog/generated/index.json` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2596 [低][カタログ][検証] モデル別既定 `prompt` / `placeholder` の日英ローカライズ整合性と自然さ点検 — 未着手
  - [ ] T2596.1 [低][カタログ] `prompt` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2596.1.1 [低][検証] `prompt` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2596.1.2 [低][ライセンス] `prompt` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2596.2 [低][カタログ] `prompt` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2596.2.1 [低][Python] `prompt` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2596.2.2 [低][UI] `prompt` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2596.3 [低][検証] `prompt` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2596.3.1 [低][テスト] `prompt` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2596.3.2 [低][CI] `prompt` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2597 [低][カタログ][検証] Speculative Decoding 推奨ドラフトペア定義の語彙一致・トークナイザ互換自動検証 — 未着手
  - [ ] T2597.1 [低][カタログ] 「### T2597 [低][カタログ][検証] Speculative Deco…」 のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2597.1.1 [低][検証] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2597.1.2 [低][ライセンス] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2597.2 [低][カタログ] 「### T2597 [低][カタログ][検証] Speculative Deco…」 のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2597.2.1 [低][Python] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2597.2.2 [低][UI] 「### T2597 [低][カタログ][検証] Speculative Deco…」 のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2597.3 [低][検証] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2597.3.1 [低][テスト] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2597.3.2 [低][CI] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apache-2.0 / MIT / Gemma / Llama Community 等）のバッジ分類正確性監査 — 未着手
  - [ ] T2598.1 [低][カタログ] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2598.1.1 [低][検証] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2598.1.2 [低][ライセンス] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2598.2 [低][カタログ] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2598.2.1 [低][Python] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2598.2.2 [低][UI] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2598.3 [低][検証] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2598.3.1 [低][テスト] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2598.3.2 [低][CI] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレート・自動検証チェックリスト（変換・PPL・ライセンス・サイズ）整備 — 未着手
  - [ ] T2599.1 [低][カタログ] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2599.1.1 [低][検証] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2599.1.2 [低][ライセンス] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2599.2 [低][カタログ] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2599.2.1 [低][Python] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2599.2.2 [低][UI] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2599.3 [低][検証] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2599.3.1 [低][テスト] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2599.3.2 [低][CI] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2600 [低][カタログ][ドキュメント] `docs/notes/adding/models-list.md` を最新の `catalog/schema.json` と Python 検証ツール手順へ同期 — 未着手
  - [ ] T2600.1 [低][カタログ] `docs/notes/adding/models-list.md` のメタデータ・URL・ライセンス実態監査 — 未着手
    - [ ] T2600.1.1 [低][検証] `docs/notes/adding/models-list.md` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 未着手
    - [ ] T2600.1.2 [低][ライセンス] `docs/notes/adding/models-list.md` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 未着手
  - [ ] T2600.2 [低][カタログ] `docs/notes/adding/models-list.md` のカタログ定義修正と生成物再ビルド — 未着手
    - [ ] T2600.2.1 [低][Python] `docs/notes/adding/models-list.md` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 未着手
    - [ ] T2600.2.2 [低][UI] `docs/notes/adding/models-list.md` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 未着手
  - [ ] T2600.3 [低][検証] `docs/notes/adding/models-list.md` の自動検証ゲート・リンクチェック通過確認 — 未着手
    - [ ] T2600.3.1 [低][テスト] `docs/notes/adding/models-list.md` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 未着手
    - [ ] T2600.3.2 [低][CI] `docs/notes/adding/models-list.md` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 未着手
- [ ] T2601 [低][ツール][スクリプト] `scripts/build_benchmark_tables.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2601.1 [低][CI] `scripts/build_benchmark_tables.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2601.1.1 [低][分析] `scripts/build_benchmark_tables.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2601.1.2 [低][設計] `scripts/build_benchmark_tables.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2601.2 [低][実装] `scripts/build_benchmark_tables.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2601.2.1 [低][実装] `scripts/build_benchmark_tables.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2601.2.2 [低][検証] `scripts/build_benchmark_tables.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2601.3 [低][CI] `scripts/build_benchmark_tables.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2601.3.1 [低][CI] `scripts/build_benchmark_tables.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2601.3.2 [低][記録] `scripts/build_benchmark_tables.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2604 [低][ツール][スクリプト] `scripts/build_models_facts.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2604.1 [低][CI] `scripts/build_models_facts.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2604.1.1 [低][分析] `scripts/build_models_facts.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2604.1.2 [低][設計] `scripts/build_models_facts.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2604.2 [低][実装] `scripts/build_models_facts.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2604.2.1 [低][実装] `scripts/build_models_facts.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2604.2.2 [低][検証] `scripts/build_models_facts.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2604.3 [低][CI] `scripts/build_models_facts.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2604.3.1 [低][CI] `scripts/build_models_facts.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2604.3.2 [低][記録] `scripts/build_models_facts.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2605 [低][ツール][スクリプト] `scripts/build_ui_static.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2605.1 [低][CI] `scripts/build_ui_static.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2605.1.1 [低][分析] `scripts/build_ui_static.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2605.1.2 [低][設計] `scripts/build_ui_static.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2605.2 [低][実装] `scripts/build_ui_static.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2605.2.1 [低][実装] `scripts/build_ui_static.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2605.2.2 [低][検証] `scripts/build_ui_static.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2605.3 [低][CI] `scripts/build_ui_static.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2605.3.1 [低][CI] `scripts/build_ui_static.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2605.3.2 [低][記録] `scripts/build_ui_static.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2606 [低][ツール][スクリプト] `scripts/build_wgsl.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2606.1 [低][CI] `scripts/build_wgsl.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2606.1.1 [低][分析] `scripts/build_wgsl.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2606.1.2 [低][設計] `scripts/build_wgsl.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2606.2 [低][実装] `scripts/build_wgsl.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2606.2.1 [低][実装] `scripts/build_wgsl.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2606.2.2 [低][検証] `scripts/build_wgsl.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2606.3 [低][CI] `scripts/build_wgsl.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2606.3.1 [低][CI] `scripts/build_wgsl.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2606.3.2 [低][記録] `scripts/build_wgsl.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2607 [低][ツール][スクリプト] `scripts/build_wgsl.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2607.1 [低][CI] `scripts/build_wgsl.ts` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2607.1.1 [低][分析] `scripts/build_wgsl.ts` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2607.1.2 [低][設計] `scripts/build_wgsl.ts` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2607.2 [低][実装] `scripts/build_wgsl.ts` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2607.2.1 [低][実装] `scripts/build_wgsl.ts` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2607.2.2 [低][検証] `scripts/build_wgsl.ts` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2607.3 [低][CI] `scripts/build_wgsl.ts` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2607.3.1 [低][CI] `scripts/build_wgsl.ts` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2607.3.2 [低][記録] `scripts/build_wgsl.ts` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2608 [低][ツール][スクリプト] `scripts/calc_imatrix.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2608.1 [低][CI] `scripts/calc_imatrix.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2608.1.1 [低][分析] `scripts/calc_imatrix.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2608.1.2 [低][設計] `scripts/calc_imatrix.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2608.2 [低][実装] `scripts/calc_imatrix.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2608.2.1 [低][実装] `scripts/calc_imatrix.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2608.2.2 [低][検証] `scripts/calc_imatrix.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2608.3 [低][CI] `scripts/calc_imatrix.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2608.3.1 [低][CI] `scripts/calc_imatrix.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2608.3.2 [低][記録] `scripts/calc_imatrix.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2609 [低][ツール][スクリプト] `scripts/check_hf_links.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2609.1 [低][CI] `scripts/check_hf_links.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2609.1.1 [低][分析] `scripts/check_hf_links.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2609.1.2 [低][設計] `scripts/check_hf_links.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2609.2 [低][実装] `scripts/check_hf_links.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2609.2.1 [低][実装] `scripts/check_hf_links.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2609.2.2 [低][検証] `scripts/check_hf_links.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2609.3 [低][CI] `scripts/check_hf_links.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2609.3.1 [低][CI] `scripts/check_hf_links.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2609.3.2 [低][記録] `scripts/check_hf_links.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2611 [低][ツール][スクリプト] `scripts/ci/check_workflows.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2611.1 [低][CI] `scripts/ci/check_workflows.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2611.1.1 [低][分析] `scripts/ci/check_workflows.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2611.1.2 [低][設計] `scripts/ci/check_workflows.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2611.2 [低][実装] `scripts/ci/check_workflows.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2611.2.1 [低][実装] `scripts/ci/check_workflows.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2611.2.2 [低][検証] `scripts/ci/check_workflows.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2611.3 [低][CI] `scripts/ci/check_workflows.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2611.3.1 [低][CI] `scripts/ci/check_workflows.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2611.3.2 [低][記録] `scripts/ci/check_workflows.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2612 [低][ツール][スクリプト] `scripts/convert_hf.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2612.1 [低][CI] `scripts/convert_hf.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2612.1.1 [低][分析] `scripts/convert_hf.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2612.1.2 [低][設計] `scripts/convert_hf.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2612.2 [低][実装] `scripts/convert_hf.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2612.2.1 [低][実装] `scripts/convert_hf.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2612.2.2 [低][検証] `scripts/convert_hf.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2612.3 [低][CI] `scripts/convert_hf.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2612.3.1 [低][CI] `scripts/convert_hf.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2612.3.2 [低][記録] `scripts/convert_hf.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2613 [低][ツール][スクリプト] `scripts/coverage_report.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2613.1 [低][CI] `scripts/coverage_report.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2613.1.1 [低][分析] `scripts/coverage_report.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2613.1.2 [低][設計] `scripts/coverage_report.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2613.2 [低][実装] `scripts/coverage_report.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2613.2.1 [低][実装] `scripts/coverage_report.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2613.2.2 [低][検証] `scripts/coverage_report.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2613.3 [低][CI] `scripts/coverage_report.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2613.3.1 [低][CI] `scripts/coverage_report.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2613.3.2 [低][記録] `scripts/coverage_report.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2614 [低][ツール][スクリプト] `scripts/export_catalog.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2614.1 [低][CI] `scripts/export_catalog.ts` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2614.1.1 [低][分析] `scripts/export_catalog.ts` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2614.1.2 [低][設計] `scripts/export_catalog.ts` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2614.2 [低][実装] `scripts/export_catalog.ts` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2614.2.1 [低][実装] `scripts/export_catalog.ts` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2614.2.2 [低][検証] `scripts/export_catalog.ts` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2614.3 [低][CI] `scripts/export_catalog.ts` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2614.3.1 [低][CI] `scripts/export_catalog.ts` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2614.3.2 [低][記録] `scripts/export_catalog.ts` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2615 [低][ツール][スクリプト] `scripts/fetch_translations.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2615.1 [低][CI] `scripts/fetch_translations.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2615.1.1 [低][分析] `scripts/fetch_translations.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2615.1.2 [低][設計] `scripts/fetch_translations.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2615.2 [低][実装] `scripts/fetch_translations.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2615.2.1 [低][実装] `scripts/fetch_translations.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2615.2.2 [低][検証] `scripts/fetch_translations.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2615.3 [低][CI] `scripts/fetch_translations.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2615.3.1 [低][CI] `scripts/fetch_translations.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2615.3.2 [低][記録] `scripts/fetch_translations.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2618 [低][ツール][スクリプト] `scripts/python_archive.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2618.1 [低][CI] `scripts/python_archive.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2618.1.1 [低][分析] `scripts/python_archive.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2618.1.2 [低][設計] `scripts/python_archive.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2618.2 [低][実装] `scripts/python_archive.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2618.2.1 [低][実装] `scripts/python_archive.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2618.2.2 [低][検証] `scripts/python_archive.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2618.3 [低][CI] `scripts/python_archive.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2618.3.1 [低][CI] `scripts/python_archive.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2618.3.2 [低][記録] `scripts/python_archive.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2619 [低][ツール][スクリプト] `scripts/python_facts.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2619.1 [低][CI] `scripts/python_facts.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2619.1.1 [低][分析] `scripts/python_facts.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2619.1.2 [低][設計] `scripts/python_facts.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2619.2 [低][実装] `scripts/python_facts.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2619.2.1 [低][実装] `scripts/python_facts.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2619.2.2 [低][検証] `scripts/python_facts.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2619.3 [低][CI] `scripts/python_facts.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2619.3.1 [低][CI] `scripts/python_facts.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2619.3.2 [低][記録] `scripts/python_facts.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2620 [低][ツール][スクリプト] `scripts/quantize.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2620.1 [低][CI] `scripts/quantize.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2620.1.1 [低][分析] `scripts/quantize.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2620.1.2 [低][設計] `scripts/quantize.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2620.2 [低][実装] `scripts/quantize.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2620.2.1 [低][実装] `scripts/quantize.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2620.2.2 [低][検証] `scripts/quantize.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2620.3 [低][CI] `scripts/quantize.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2620.3.1 [低][CI] `scripts/quantize.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2620.3.2 [低][記録] `scripts/quantize.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2621 [低][ツール][スクリプト] `scripts/serve_dist.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2621.1 [低][CI] `scripts/serve_dist.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2621.1.1 [低][分析] `scripts/serve_dist.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2621.1.2 [低][設計] `scripts/serve_dist.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2621.2 [低][実装] `scripts/serve_dist.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2621.2.1 [低][実装] `scripts/serve_dist.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2621.2.2 [低][検証] `scripts/serve_dist.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2621.3 [低][CI] `scripts/serve_dist.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2621.3.1 [低][CI] `scripts/serve_dist.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2621.3.2 [低][記録] `scripts/serve_dist.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2623 [低][ツール][スクリプト] `scripts/update_catalog_entry.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2623.1 [低][CI] `scripts/update_catalog_entry.ts` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2623.1.1 [低][分析] `scripts/update_catalog_entry.ts` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2623.1.2 [低][設計] `scripts/update_catalog_entry.ts` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2623.2 [低][実装] `scripts/update_catalog_entry.ts` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2623.2.1 [低][実装] `scripts/update_catalog_entry.ts` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2623.2.2 [低][検証] `scripts/update_catalog_entry.ts` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2623.3 [低][CI] `scripts/update_catalog_entry.ts` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2623.3.1 [低][CI] `scripts/update_catalog_entry.ts` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2623.3.2 [低][記録] `scripts/update_catalog_entry.ts` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2625 [低][ツール][スクリプト] `scripts/verify_catalog.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
  - [ ] T2625.1 [低][CI] `scripts/verify_catalog.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2625.1.1 [低][分析] `scripts/verify_catalog.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2625.1.2 [低][設計] `scripts/verify_catalog.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2625.2 [低][実装] `scripts/verify_catalog.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2625.2.1 [低][実装] `scripts/verify_catalog.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2625.2.2 [低][検証] `scripts/verify_catalog.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2625.3 [低][CI] `scripts/verify_catalog.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2625.3.1 [低][CI] `scripts/verify_catalog.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2625.3.2 [低][記録] `scripts/verify_catalog.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2629 [低][CI][ワークフロー] `.github/workflows/catalog-links.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
  - [ ] T2629.1 [低][CI] `.github/workflows/catalog-links.yml` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2629.1.1 [低][分析] `.github/workflows/catalog-links.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2629.1.2 [低][設計] `.github/workflows/catalog-links.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2629.2 [低][実装] `.github/workflows/catalog-links.yml` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2629.2.1 [低][実装] `.github/workflows/catalog-links.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2629.2.2 [低][検証] `.github/workflows/catalog-links.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2629.3 [低][CI] `.github/workflows/catalog-links.yml` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2629.3.1 [低][CI] `.github/workflows/catalog-links.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2629.3.2 [低][記録] `.github/workflows/catalog-links.yml` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2630 [低][CI][ワークフロー] `.github/workflows/coi.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
  - [ ] T2630.1 [低][CI] `.github/workflows/coi.yml` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2630.1.1 [低][分析] `.github/workflows/coi.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2630.1.2 [低][設計] `.github/workflows/coi.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2630.2 [低][実装] `.github/workflows/coi.yml` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2630.2.1 [低][実装] `.github/workflows/coi.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2630.2.2 [低][検証] `.github/workflows/coi.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2630.3 [低][CI] `.github/workflows/coi.yml` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2630.3.1 [低][CI] `.github/workflows/coi.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2630.3.2 [低][記録] `.github/workflows/coi.yml` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2632 [低][CI][ワークフロー] `.github/workflows/draft.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
  - [ ] T2632.1 [低][CI] `.github/workflows/draft.yml` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2632.1.1 [低][分析] `.github/workflows/draft.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2632.1.2 [低][設計] `.github/workflows/draft.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2632.2 [低][実装] `.github/workflows/draft.yml` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2632.2.1 [低][実装] `.github/workflows/draft.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2632.2.2 [低][検証] `.github/workflows/draft.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2632.3 [低][CI] `.github/workflows/draft.yml` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2632.3.1 [低][CI] `.github/workflows/draft.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2632.3.2 [低][記録] `.github/workflows/draft.yml` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2633 [低][CI][ワークフロー] `.github/workflows/fetch.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
  - [ ] T2633.1 [低][CI] `.github/workflows/fetch.yml` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2633.1.1 [低][分析] `.github/workflows/fetch.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2633.1.2 [低][設計] `.github/workflows/fetch.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2633.2 [低][実装] `.github/workflows/fetch.yml` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2633.2.1 [低][実装] `.github/workflows/fetch.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2633.2.2 [低][検証] `.github/workflows/fetch.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2633.3 [低][CI] `.github/workflows/fetch.yml` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2633.3.1 [低][CI] `.github/workflows/fetch.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2633.3.2 [低][記録] `.github/workflows/fetch.yml` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2638 [低][CI][ワークフロー] `.github/workflows/quant-quality.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
  - [ ] T2638.1 [低][CI] `.github/workflows/quant-quality.yml` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2638.1.1 [低][分析] `.github/workflows/quant-quality.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2638.1.2 [低][設計] `.github/workflows/quant-quality.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2638.2 [低][実装] `.github/workflows/quant-quality.yml` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2638.2.1 [低][実装] `.github/workflows/quant-quality.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2638.2.2 [低][検証] `.github/workflows/quant-quality.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2638.3 [低][CI] `.github/workflows/quant-quality.yml` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2638.3.1 [低][CI] `.github/workflows/quant-quality.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2638.3.2 [低][記録] `.github/workflows/quant-quality.yml` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2639 [低][CI][ワークフロー] `.github/workflows/slow.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
  - [ ] T2639.1 [低][CI] `.github/workflows/slow.yml` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2639.1.1 [低][分析] `.github/workflows/slow.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2639.1.2 [低][設計] `.github/workflows/slow.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2639.2 [低][実装] `.github/workflows/slow.yml` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2639.2.1 [低][実装] `.github/workflows/slow.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2639.2.2 [低][検証] `.github/workflows/slow.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2639.3 [低][CI] `.github/workflows/slow.yml` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2639.3.1 [低][CI] `.github/workflows/slow.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2639.3.2 [低][記録] `.github/workflows/slow.yml` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2641 [低][CI][ワークフロー] `.github/workflows/threads.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
  - [ ] T2641.1 [低][CI] `.github/workflows/threads.yml` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2641.1.1 [低][分析] `.github/workflows/threads.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2641.1.2 [低][設計] `.github/workflows/threads.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2641.2 [低][実装] `.github/workflows/threads.yml` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2641.2.1 [低][実装] `.github/workflows/threads.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2641.2.2 [低][検証] `.github/workflows/threads.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2641.3 [低][CI] `.github/workflows/threads.yml` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2641.3.1 [低][CI] `.github/workflows/threads.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2641.3.2 [低][記録] `.github/workflows/threads.yml` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2685 [低][CI][ツール] `Makefile` ターゲット一覧と依存関係グラフの健全性検証（`make -n` ドライランテスト） — 未着手
  - [ ] T2685.1 [低][CI] `Makefile` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2685.1.1 [低][分析] `Makefile` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2685.1.2 [低][設計] `Makefile` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2685.2 [低][実装] `Makefile` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2685.2.1 [低][実装] `Makefile` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2685.2.2 [低][検証] `Makefile` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2685.3 [低][CI] `Makefile` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2685.3.1 [低][CI] `Makefile` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2685.3.2 [低][記録] `Makefile` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2686 [低][CI][テスト] ロケール依存（`LC_ALL=C` vs `ja_JP.UTF-8`）・タイムゾーン依存（`UTC` vs `Asia/Tokyo`）テストの網羅確認 — 未着手
  - [ ] T2686.1 [低][CI] `LC_ALL=C` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2686.1.1 [低][分析] `LC_ALL=C` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2686.1.2 [低][設計] `LC_ALL=C` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2686.2 [低][実装] `LC_ALL=C` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2686.2.1 [低][実装] `LC_ALL=C` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2686.2.2 [低][検証] `LC_ALL=C` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2686.3 [低][CI] `LC_ALL=C` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2686.3.1 [低][CI] `LC_ALL=C` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2686.3.2 [低][記録] `LC_ALL=C` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-8 BOM 混入禁止・実行権限ビット検査の軽量リント追加 — 未着手
  - [ ] T2687.1 [低][CI] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2687.1.1 [低][分析] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2687.1.2 [低][設計] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2687.2 [低][実装] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2687.2.1 [低][実装] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2687.2.2 [低][検証] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2687.3 [低][CI] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2687.3.1 [低][CI] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2687.3.2 [低][記録] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2688 [低][CI][テスト] `tests/make/` 配下のビルド・生成物テストのキャッシュ汚染耐性確認 — 未着手
  - [ ] T2688.1 [低][CI] `tests/make/` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2688.1.1 [低][分析] `tests/make/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2688.1.2 [低][設計] `tests/make/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2688.2 [低][実装] `tests/make/` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2688.2.1 [低][実装] `tests/make/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2688.2.2 [低][検証] `tests/make/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2688.3 [低][CI] `tests/make/` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2688.3.1 [低][CI] `tests/make/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2688.3.2 [低][記録] `tests/make/` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2689 [低][CI][テスト] 夜間スケジュール実行（`cron`）の時刻分散と GitHub Actions 混雑回避再点検 — 未着手
  - [ ] T2689.1 [低][CI] `cron` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2689.1.1 [低][分析] `cron` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2689.1.2 [低][設計] `cron` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2689.2 [低][実装] `cron` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2689.2.1 [低][実装] `cron` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2689.2.2 [低][検証] `cron` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2689.3 [低][CI] `cron` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2689.3.1 [低][CI] `cron` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2689.3.2 [低][記録] `cron` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2690 [低][CI][テスト] CI アーティファクト保持期間（7日/30日）の最適化によるストレージ使用量抑制 — 未着手
  - [ ] T2690.1 [低][CI] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2690.1.1 [低][分析] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2690.1.2 [低][設計] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2690.2 [低][実装] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2690.2.1 [低][実装] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2690.2.2 [低][検証] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2690.3 [低][CI] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2690.3.1 [低][CI] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2690.3.2 [低][記録] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2691 [低][CI][テスト] テスト内の一時ファイル生成がすべて `os.tmpdir()` / `tmp_path` を使いリポジトリ内を汚さないことの自動検査 — 未着手
  - [ ] T2691.1 [低][CI] `os.tmpdir()` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2691.1.1 [低][分析] `os.tmpdir()` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2691.1.2 [低][設計] `os.tmpdir()` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2691.2 [低][実装] `os.tmpdir()` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2691.2.1 [低][実装] `os.tmpdir()` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2691.2.2 [低][検証] `os.tmpdir()` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2691.3 [低][CI] `os.tmpdir()` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2691.3.1 [低][CI] `os.tmpdir()` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2691.3.2 [低][記録] `os.tmpdir()` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2692 [低][CI][テスト] `tests/contracts/` のテスト命名・タグ規約統一と実行時間上位ファイルの最適化 — 未着手
  - [ ] T2692.1 [低][CI] `tests/contracts/` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2692.1.1 [低][分析] `tests/contracts/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2692.1.2 [低][設計] `tests/contracts/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2692.2 [低][実装] `tests/contracts/` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2692.2.1 [低][実装] `tests/contracts/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2692.2.2 [低][検証] `tests/contracts/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2692.3 [低][CI] `tests/contracts/` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2692.3.1 [低][CI] `tests/contracts/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2692.3.2 [低][記録] `tests/contracts/` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2693 [低][CI][テスト] `tests/runtime/` 59 本のテストのカバレッジ重複整理と不足パス補完 — 未着手
  - [ ] T2693.1 [低][CI] `tests/runtime/` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2693.1.1 [低][分析] `tests/runtime/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2693.1.2 [低][設計] `tests/runtime/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2693.2 [低][実装] `tests/runtime/` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2693.2.1 [低][実装] `tests/runtime/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2693.2.2 [低][検証] `tests/runtime/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2693.3 [低][CI] `tests/runtime/` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2693.3.1 [低][CI] `tests/runtime/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2693.3.2 [低][記録] `tests/runtime/` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2694 [低][CI][テスト] `tests/browser/` 27 本のテストに対する Chromium / Firefox / WebKit 3 エンジン対応マトリクス表整備 — 未着手
  - [ ] T2694.1 [低][CI] `tests/browser/` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2694.1.1 [低][分析] `tests/browser/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2694.1.2 [低][設計] `tests/browser/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2694.2 [低][実装] `tests/browser/` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2694.2.1 [低][実装] `tests/browser/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2694.2.2 [低][検証] `tests/browser/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2694.3 [低][CI] `tests/browser/` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2694.3.1 [低][CI] `tests/browser/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2694.3.2 [低][記録] `tests/browser/` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2695 [低][CI][テスト] GitHub Pages デプロイ後のライブサイト外形監視（主要 3 ページ `/`, `/benchmark/`, `/decide/` + 主要アセット HTTP 200）自動化 — 未着手
  - [ ] T2695.1 [低][CI] `/` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2695.1.1 [低][分析] `/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2695.1.2 [低][設計] `/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2695.2 [低][実装] `/` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2695.2.1 [低][実装] `/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2695.2.2 [低][検証] `/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2695.3 [低][CI] `/` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2695.3.1 [低][CI] `/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2695.3.2 [低][記録] `/` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2696 [低][CI][ドキュメント] CI ワークフロー一覧・トリガー条件・失敗時対応プレイブックを `docs/notes/` に整理 — 未着手
  - [ ] T2696.1 [低][CI] `docs/notes/` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2696.1.1 [低][分析] `docs/notes/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2696.1.2 [低][設計] `docs/notes/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2696.2 [低][実装] `docs/notes/` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2696.2.1 [低][実装] `docs/notes/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2696.2.2 [低][検証] `docs/notes/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2696.3 [低][CI] `docs/notes/` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2696.3.1 [低][CI] `docs/notes/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2696.3.2 [低][記録] `docs/notes/` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2697 [低][CI][テスト] `tests/unit/test_python_ts_boundary.py` のファイル数集計と除外ルール妥当性の定期監査 — 未着手
  - [ ] T2697.1 [低][CI] `tests/unit/test_python_ts_boundary.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2697.1.1 [低][分析] `tests/unit/test_python_ts_boundary.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2697.1.2 [低][設計] `tests/unit/test_python_ts_boundary.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2697.2 [低][実装] `tests/unit/test_python_ts_boundary.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2697.2.1 [低][実装] `tests/unit/test_python_ts_boundary.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2697.2.2 [低][検証] `tests/unit/test_python_ts_boundary.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2697.3 [低][CI] `tests/unit/test_python_ts_boundary.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2697.3.1 [低][CI] `tests/unit/test_python_ts_boundary.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2697.3.2 [低][記録] `tests/unit/test_python_ts_boundary.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2698 [低][CI][テスト] `scripts/gen_changelog.py` の大規模タスク数（1500〜3000 件）処理性能と出力可読性検証 — 未着手
  - [ ] T2698.1 [低][CI] `scripts/gen_changelog.py` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2698.1.1 [低][分析] `scripts/gen_changelog.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2698.1.2 [低][設計] `scripts/gen_changelog.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2698.2 [低][実装] `scripts/gen_changelog.py` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2698.2.1 [低][実装] `scripts/gen_changelog.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2698.2.2 [低][検証] `scripts/gen_changelog.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2698.3 [低][CI] `scripts/gen_changelog.py` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2698.3.1 [低][CI] `scripts/gen_changelog.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2698.3.2 [低][記録] `scripts/gen_changelog.py` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルスチェック自動サマリ生成スクリプト整備 — 未着手
  - [ ] T2699.1 [低][CI] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2699.1.1 [低][分析] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2699.1.2 [低][設計] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2699.2 [低][実装] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2699.2.1 [低][実装] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2699.2.2 [低][検証] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2699.3 [低][CI] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2699.3.1 [低][CI] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2699.3.2 [低][記録] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2700 [低][CI][テスト] テストカバレッジと実行時間のバランス指標（テスト効率スコア）計測導入 — 未着手
  - [ ] T2700.1 [低][CI] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2700.1.1 [低][分析] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2700.1.2 [低][設計] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2700.2 [低][実装] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2700.2.1 [低][実装] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2700.2.2 [低][検証] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2700.3 [低][CI] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2700.3.1 [低][CI] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2700.3.2 [低][記録] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2823 [低][RAG] RAG インデックスのインクリメンタル追加・個別ファイル削除時の再構築コスト最小化 — 未着手
  - [ ] T2823.1 [低][RAG] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2823.1.1 [低][分析] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2823.1.2 [低][設計] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2823.2 [低][RAG] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2823.2.1 [低][実装] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2823.2.2 [低][整合] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2823.3 [低][検証] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2823.3.1 [低][テスト] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2823.3.2 [低][CI] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決・キーワード抽出）の小型モデル向け軽量実装評価 — 未着手
  - [ ] T2824.1 [低][RAG] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2824.1.1 [低][分析] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2824.1.2 [低][設計] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2824.2 [低][RAG] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2824.2.1 [低][実装] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2824.2.2 [低][整合] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2824.3 [低][検証] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2824.3.1 [低][テスト] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2824.3.2 [低][CI] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未満）時のフォールバックプロンプト（資料外であることを明示）検証 — 未着手
  - [ ] T2825.1 [低][RAG] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2825.1.1 [低][分析] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2825.1.2 [低][設計] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2825.2 [低][RAG] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2825.2.1 [低][実装] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2825.2.2 [低][整合] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2825.3 [低][検証] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2825.3.1 [低][テスト] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2825.3.2 [低][CI] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チャンク先頭へ自動付与する表形式チャンカーテスト — 未着手
  - [ ] T2826.1 [低][RAG] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2826.1.1 [低][分析] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2826.1.2 [低][設計] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2826.2 [低][RAG] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2826.2.1 [低][実装] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2826.2.2 [低][整合] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2826.3 [低][検証] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2826.3.1 [低][テスト] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2826.3.2 [低][CI] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2827 [低][RAG] JSON / YAML 設定ファイル添付時のパス階層（`a.b.c`）保持チャンキングテスト — 未着手
  - [ ] T2827.1 [低][RAG] `a.b.c` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2827.1.1 [低][分析] `a.b.c` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2827.1.2 [低][設計] `a.b.c` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2827.2 [低][RAG] `a.b.c` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2827.2.1 [低][実装] `a.b.c` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2827.2.2 [低][整合] `a.b.c` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2827.3 [低][検証] `a.b.c` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2827.3.1 [低][テスト] `a.b.c` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2827.3.2 [低][CI] `a.b.c` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボリック索引ブースト評価 — 未着手
  - [ ] T2828.1 [低][RAG] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2828.1.1 [低][分析] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2828.1.2 [低][設計] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2828.2 [低][RAG] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2828.2.1 [低][実装] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2828.2.2 [低][整合] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2828.3 [低][検証] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2828.3.1 [低][テスト] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2828.3.2 [低][CI] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）時の自動再インデックスと通知テスト — 未着手
  - [ ] T2829.1 [低][RAG] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2829.1.1 [低][分析] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2829.1.2 [低][設計] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2829.2 [低][RAG] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2829.2.1 [低][実装] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2829.2.2 [低][整合] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2829.3 [低][検証] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2829.3.1 [低][テスト] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2829.3.2 [低][CI] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操作・一括削除・サイズ合計表示の a11y 検証 — 未着手
  - [ ] T2830.1 [低][RAG] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2830.1.1 [低][分析] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2830.1.2 [低][設計] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2830.2 [低][RAG] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2830.2.1 [低][実装] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2830.2.2 [低][整合] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2830.3 [低][検証] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2830.3.1 [低][テスト] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2830.3.2 [低][CI] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰り返し JSON 生成時のコンパイル時間ゼロ化検証 — 未着手
  - [ ] T2838.1 [低][構造化出力] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2838.1.1 [低][分析] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2838.1.2 [低][設計] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2838.2 [低][構造化出力] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2838.2.1 [低][実装] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2838.2.2 [低][整合] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2838.3 [低][検証] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2838.3.1 [低][テスト] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2838.3.2 [低][CI] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）での再帰制限・スタック安全ガードテスト — 未着手
  - [ ] T2839.1 [低][構造化出力] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2839.1.1 [低][分析] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2839.1.2 [低][設計] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2839.2 [低][構造化出力] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2839.2.1 [低][実装] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2839.2.2 [低][整合] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2839.3 [低][検証] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2839.3.1 [低][テスト] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2839.3.2 [低][CI] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2840 [低][構造化出力] TypeScript 型定義またはサンプル JSON からの簡易 JSON Schema 自動推定ヘルパ検討 — 未着手
  - [ ] T2840.1 [低][構造化出力] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2840.1.1 [低][分析] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2840.1.2 [低][設計] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2840.2 [低][構造化出力] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2840.2.1 [低][実装] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2840.2.2 [低][整合] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2840.3 [低][検証] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2840.3.1 [低][テスト] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2840.3.2 [低][CI] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・JSON/CSV ワンクリックダウンロード UI 検討 — 未着手
  - [ ] T2841.1 [低][構造化出力] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2841.1.1 [低][分析] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2841.1.2 [低][設計] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2841.2 [低][構造化出力] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2841.2.1 [低][実装] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2841.2.2 [低][整合] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2841.3 [低][検証] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2841.3.1 [低][テスト] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2841.3.2 [低][CI] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2842 [低][構造化出力] 正規表現 `pattern` 制約の文字クラス（Unicode プロパティ・日本語範囲）対応境界テスト — 未着手
  - [ ] T2842.1 [低][構造化出力] `pattern` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2842.1.1 [低][分析] `pattern` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2842.1.2 [低][設計] `pattern` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2842.2 [低][構造化出力] `pattern` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2842.2.1 [低][実装] `pattern` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2842.2.2 [低][整合] `pattern` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2842.3 [低][検証] `pattern` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2842.3.1 [低][テスト] `pattern` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2842.3.2 [低][CI] `pattern` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2843 [低][構造化出力] JSON Schema `date` / `date-time` / `email` / `uri` フォーマットプリセットの文法テスト — 未着手
  - [ ] T2843.1 [低][構造化出力] `date` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2843.1.1 [低][分析] `date` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2843.1.2 [低][設計] `date` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2843.2 [低][構造化出力] `date` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2843.2.1 [低][実装] `date` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2843.2.2 [低][整合] `date` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2843.3 [低][検証] `date` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2843.3.1 [低][テスト] `date` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2843.3.2 [低][CI] `date` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2844 [低][構造化出力] ストリーミング中の部分 JSON ライブバリデーションと完了時 100% 適合バッジ表示 — 未着手
  - [ ] T2844.1 [低][構造化出力] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2844.1.1 [低][分析] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2844.1.2 [低][設計] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2844.2 [低][構造化出力] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2844.2.1 [低][実装] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2844.2.2 [低][整合] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2844.3 [低][検証] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2844.3.1 [低][テスト] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2844.3.2 [低][CI] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL / NDJSON）文法モードのテスト追加 — 未着手
  - [ ] T2845.1 [低][構造化出力] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2845.1.1 [低][分析] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2845.1.2 [低][設計] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2845.2 [低][構造化出力] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2845.2.1 [低][実装] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2845.2.2 [低][整合] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2845.3 [低][検証] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2845.3.1 [低][テスト] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2845.3.2 [低][CI] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2856 [低][ツール] 内蔵計算ツール（高精度 `Decimal` / 数式評価）のゼロ除算・巨大指数（`10**10**10`）防御テスト — 未着手
  - [ ] T2856.1 [低][CI] `Decimal` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2856.1.1 [低][分析] `Decimal` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2856.1.2 [低][設計] `Decimal` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2856.2 [低][実装] `Decimal` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2856.2.1 [低][実装] `Decimal` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2856.2.2 [低][検証] `Decimal` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2856.3 [低][CI] `Decimal` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2856.3.1 [低][CI] `Decimal` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2856.3.2 [低][記録] `Decimal` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイムゾーン反映とテスト用固定時刻注入対応 — 未着手
  - [ ] T2857.1 [低][CI] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2857.1.1 [低][分析] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2857.1.2 [低][設計] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2857.2 [低][実装] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2857.2.1 [低][実装] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2857.2.2 [低][検証] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2857.3 [低][CI] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2857.3.1 [低][CI] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2857.3.2 [低][記録] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の変更点と運用手順を関連ドキュメントへ反映 — 未着手
- [ ] T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（接続中/切断/エラー）の設定パネル表示整備 — 未着手
  - [ ] T2858.1 [低][MCP] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2858.1.1 [低][分析] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2858.1.2 [低][設計] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2858.2 [低][MCP] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2858.2.1 [低][実装] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2858.2.2 [低][整合] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2858.3 [低][検証] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2858.3.1 [低][テスト] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2858.3.2 [低][CI] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2859 [低][コード実行] サンドボックス内で添付 CSV / JSON ファイルを読み取り専用マウントしてデータ分析できる連携検証 — 未着手
  - [ ] T2859.1 [低][コード実行] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2859.1.1 [低][分析] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2859.1.2 [低][設計] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2859.2 [低][コード実行] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2859.2.1 [低][実装] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2859.2.2 [低][整合] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2859.3 [低][検証] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2859.3.1 [低][テスト] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2859.3.2 [低][CI] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2860 [低][コード実行] サンドボックスリセット（「Python 状態を初期化」）ボタンと変数クリア確認テスト — 未着手
  - [ ] T2860.1 [低][コード実行] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2860.1.1 [低][分析] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2860.1.2 [低][設計] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2860.2 [低][コード実行] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2860.2.1 [低][実装] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2860.2.2 [低][整合] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2860.3 [低][検証] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2860.3.1 [低][テスト] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2860.3.2 [低][CI] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2881 [低][マルチモーダル] 画像添付時の推定トークン消費量事前表示（`#context-meter` 反映） — 未着手
  - [ ] T2881.1 [低][マルチモーダル] `#context-meter` の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2881.1.1 [低][分析] `#context-meter` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2881.1.2 [低][設計] `#context-meter` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2881.2 [低][マルチモーダル] `#context-meter` の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2881.2.1 [低][実装] `#context-meter` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2881.2.2 [低][整合] `#context-meter` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2881.3 [低][検証] `#context-meter` の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2881.3.1 [低][テスト] `#context-meter` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2881.3.2 [低][CI] `#context-meter` の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（無音・マイクミュート検知） — 未着手
  - [ ] T2882.1 [低][マルチモーダル] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2882.1.1 [低][分析] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2882.1.2 [低][設計] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2882.2 [低][マルチモーダル] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2882.2.1 [低][実装] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2882.2.2 [低][整合] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2882.3 [低][検証] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2882.3.1 [低][テスト] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2882.3.2 [低][CI] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィラー除去ポストプロセスオプション評価 — 未着手
  - [ ] T2883.1 [低][マルチモーダル] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2883.1.1 [低][分析] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2883.1.2 [低][設計] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2883.2 [低][マルチモーダル] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2883.2.1 [低][実装] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2883.2.2 [低][整合] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2883.3 [低][検証] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2883.3.1 [低][テスト] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2883.3.2 [低][CI] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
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
- [ ] T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段落ハイライト表示検討 — 未着手
  - [ ] T2885.1 [低][マルチモーダル] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2885.1.1 [低][分析] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2885.1.2 [低][設計] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2885.2 [低][マルチモーダル] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2885.2.1 [低][実装] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2885.2.2 [低][整合] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2885.3 [低][検証] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2885.3.1 [低][テスト] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2885.3.2 [低][CI] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャット出力内の英文を部分選択して翻訳）検討 — 未着手
  - [ ] T2886.1 [低][翻訳] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2886.1.1 [低][分析] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2886.1.2 [低][設計] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2886.2 [低][翻訳] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2886.2.1 [低][実装] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2886.2.2 [低][整合] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2886.3 [低][検証] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2886.3.1 [低][テスト] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2886.3.2 [低][CI] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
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
- [ ] T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ要約・ローカル軽量処理）の品質調整 — 未着手
  - [ ] T2888.1 [低][UI] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2888.1.1 [低][モバイル] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2888.1.2 [低][a11y] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2888.2 [低][UI] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2888.2.1 [低][実装] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2888.2.2 [低][i18n] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2888.3 [低][検証] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2888.3.1 [低][テスト] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2888.3.2 [低][ブラウザ] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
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
- [ ] T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間・tok/s・トークン数並列サマリ表示 — 未着手
  - [ ] T2890.1 [低][UI] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2890.1.1 [低][モバイル] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2890.1.2 [低][a11y] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2890.2 [低][UI] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2890.2.1 [低][実装] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2890.2.2 [低][i18n] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2890.3 [低][検証] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2890.3.1 [低][テスト] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2890.3.2 [低][ブラウザ] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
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
- [ ] T1898 [低][WebGPU][安定性] WebGPU `device.destroy()` 呼び出し後の遅延コールバック・保留中 `mapAsync` の安全なキャンセル処理検証 — 未着手
  - [ ] T1898.1 [低][調査] `device.destroy()` のブラウザ実装状況（Chrome / Firefox / Safari 既定有効化）定期追跡 — 保留
    - [ ] T1898.1.1 [低][調査] WebAssembly Relaxed/FP16 (`f16x8`) 提案の標準化ステータスと主要 3 エンジン実装状況確認 — 保留
    - [ ] T1898.1.2 [低][設計] 再開条件を満たした際の活性値帯域・float16 原本での理論ゲイン再見積もり — 保留
  - [ ] T1898.2 [低][WASM] `device.destroy()` のプロトタイプカーネル設計と数値誤差境界定義 — 保留
    - [ ] T1898.2.1 [低][WASM] `kernels/` 向け `f16x8` ドット積・フォールバック分岐インターフェース設計 — 保留
    - [ ] T1898.2.2 [低][精度] f16 活性丸めによるパープレキシティ・最大誤差許容基準の策定 — 保留
  - [ ] T1898.3 [低][検証] `device.destroy()` の実機ベンチマーク評価と採用可否判定 — 保留
    - [ ] T1898.3.1 [低][ベンチマーク] ARM64 / x86_64 実機での f32 vs f16 活性スループット比較計測 — 保留
    - [ ] T1898.3.2 [低][記録] 計測結果の `docs/notes/learned/cpu-kernels.md` 記録と本採用/継続保留判定 — 保留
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

### T1860 [低][WGSL][検証] `src/runtime/shaders/wgsl/gated_residual.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/gated_residual.wgsl`（29行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1860.1 [低][WebGPU] `src/runtime/shaders/wgsl/gated_residual.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1860.1.1 [低][WGSL] `src/runtime/shaders/wgsl/gated_residual.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1860.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/gated_residual.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1860.2 [低][WGSL] `src/runtime/shaders/wgsl/gated_residual.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1860.2.1 [低][WGSL] `src/runtime/shaders/wgsl/gated_residual.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1860.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/gated_residual.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1860.3 [低][検証] `src/runtime/shaders/wgsl/gated_residual.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1860.3.1 [低][テスト] `src/runtime/shaders/wgsl/gated_residual.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1860.3.2 [低][CI] `src/runtime/shaders/wgsl/gated_residual.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1861 [低][WGSL][検証] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl`（98行・履歴2コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1861.1 [低][WebGPU] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1861.1.1 [低][WGSL] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1861.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1861.2 [低][WGSL] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1861.2.1 [低][WGSL] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1861.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1861.3 [低][検証] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1861.3.1 [低][テスト] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1861.3.2 [低][CI] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1862 [低][WGSL][検証] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/llama4_attn.wgsl`（81行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1862.1 [低][WebGPU] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1862.1.1 [低][WGSL] `src/runtime/shaders/wgsl/llama4_attn.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1862.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1862.2 [低][WGSL] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1862.2.1 [低][WGSL] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1862.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1862.3 [低][検証] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1862.3.1 [低][テスト] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1862.3.2 [低][CI] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1863 [低][WGSL][検証] `src/runtime/shaders/wgsl/mla_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/mla_attn.wgsl`（64行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1863.1 [低][WebGPU] `src/runtime/shaders/wgsl/mla_attn.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1863.1.1 [低][WGSL] `src/runtime/shaders/wgsl/mla_attn.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1863.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/mla_attn.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1863.2 [低][WGSL] `src/runtime/shaders/wgsl/mla_attn.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1863.2.1 [低][WGSL] `src/runtime/shaders/wgsl/mla_attn.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1863.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/mla_attn.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1863.3 [低][検証] `src/runtime/shaders/wgsl/mla_attn.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1863.3.1 [低][テスト] `src/runtime/shaders/wgsl/mla_attn.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1863.3.2 [低][CI] `src/runtime/shaders/wgsl/mla_attn.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1864 [低][WGSL][検証] `src/runtime/shaders/wgsl/moe.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/moe.wgsl`（83行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1864.1 [低][WebGPU] `src/runtime/shaders/wgsl/moe.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1864.1.1 [低][WGSL] `src/runtime/shaders/wgsl/moe.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1864.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/moe.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1864.2 [低][WGSL] `src/runtime/shaders/wgsl/moe.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1864.2.1 [低][WGSL] `src/runtime/shaders/wgsl/moe.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1864.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/moe.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1864.3 [低][検証] `src/runtime/shaders/wgsl/moe.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1864.3.1 [低][テスト] `src/runtime/shaders/wgsl/moe.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1864.3.2 [低][CI] `src/runtime/shaders/wgsl/moe.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1865 [低][WGSL][検証] `src/runtime/shaders/wgsl/mxfp4.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/mxfp4.wgsl`（61行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1865.1 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1865.1.1 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1865.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1865.2 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1865.2.1 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1865.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1865.3 [低][検証] `src/runtime/shaders/wgsl/mxfp4.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1865.3.1 [低][テスト] `src/runtime/shaders/wgsl/mxfp4.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1865.3.2 [低][CI] `src/runtime/shaders/wgsl/mxfp4.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1866 [低][WGSL][検証] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl`（64行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1866.1 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1866.1.1 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1866.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1866.2 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1866.2.1 [低][WGSL] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1866.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1866.3 [低][検証] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1866.3.1 [低][テスト] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1866.3.2 [低][CI] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1867 [低][WGSL][検証] `src/runtime/shaders/wgsl/quantize.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/quantize.wgsl`（23行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1867.1 [低][WebGPU] `src/runtime/shaders/wgsl/quantize.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1867.1.1 [低][WGSL] `src/runtime/shaders/wgsl/quantize.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1867.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/quantize.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1867.2 [低][WGSL] `src/runtime/shaders/wgsl/quantize.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1867.2.1 [低][WGSL] `src/runtime/shaders/wgsl/quantize.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1867.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/quantize.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1867.3 [低][検証] `src/runtime/shaders/wgsl/quantize.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1867.3.1 [低][テスト] `src/runtime/shaders/wgsl/quantize.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1867.3.2 [低][CI] `src/runtime/shaders/wgsl/quantize.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1868 [低][WGSL][検証] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/rmsnorm.wgsl`（23行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1868.1 [低][WebGPU] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1868.1.1 [低][WGSL] `src/runtime/shaders/wgsl/rmsnorm.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1868.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1868.2 [低][WGSL] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1868.2.1 [低][WGSL] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1868.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1868.3 [低][検証] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1868.3.1 [低][テスト] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1868.3.2 [低][CI] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1869 [低][WGSL][検証] `src/runtime/shaders/wgsl/rope.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/rope.wgsl`（14行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1869.1 [低][WebGPU] `src/runtime/shaders/wgsl/rope.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1869.1.1 [低][WGSL] `src/runtime/shaders/wgsl/rope.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1869.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/rope.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1869.2 [低][WGSL] `src/runtime/shaders/wgsl/rope.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1869.2.1 [低][WGSL] `src/runtime/shaders/wgsl/rope.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1869.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/rope.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1869.3 [低][検証] `src/runtime/shaders/wgsl/rope.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1869.3.1 [低][テスト] `src/runtime/shaders/wgsl/rope.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1869.3.2 [低][CI] `src/runtime/shaders/wgsl/rope.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1870 [低][WGSL][検証] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/sparse_attn.wgsl`（32行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1870.1 [低][WebGPU] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1870.1.1 [低][WGSL] `src/runtime/shaders/wgsl/sparse_attn.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1870.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1870.2 [低][WGSL] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1870.2.1 [低][WGSL] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1870.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1870.3 [低][検証] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1870.3.1 [低][テスト] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1870.3.2 [低][CI] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1871 [低][WGSL][検証] `src/runtime/shaders/wgsl/subgroup.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/subgroup.wgsl`（32行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1871.1 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1871.1.1 [低][WGSL] `src/runtime/shaders/wgsl/subgroup.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1871.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1871.2 [低][WGSL] `src/runtime/shaders/wgsl/subgroup.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1871.2.1 [低][WGSL] `src/runtime/shaders/wgsl/subgroup.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1871.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1871.3 [低][検証] `src/runtime/shaders/wgsl/subgroup.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1871.3.1 [低][テスト] `src/runtime/shaders/wgsl/subgroup.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1871.3.2 [低][CI] `src/runtime/shaders/wgsl/subgroup.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1872 [低][WGSL][検証] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/subgroup_fallback.wgsl`（50行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1872.1 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1872.1.1 [低][WGSL] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1872.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1872.2 [低][WGSL] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1872.2.1 [低][WGSL] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1872.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1872.3 [低][検証] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1872.3.1 [低][テスト] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1872.3.2 [低][CI] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1873 [低][WGSL][検証] `src/runtime/shaders/wgsl/vit_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/vit_attn.wgsl`（47行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1873.1 [低][WebGPU] `src/runtime/shaders/wgsl/vit_attn.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1873.1.1 [低][WGSL] `src/runtime/shaders/wgsl/vit_attn.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1873.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/vit_attn.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1873.2 [低][WGSL] `src/runtime/shaders/wgsl/vit_attn.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1873.2.1 [低][WGSL] `src/runtime/shaders/wgsl/vit_attn.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1873.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/vit_attn.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1873.3 [低][検証] `src/runtime/shaders/wgsl/vit_attn.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1873.3.1 [低][テスト] `src/runtime/shaders/wgsl/vit_attn.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1873.3.2 [低][CI] `src/runtime/shaders/wgsl/vit_attn.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1874 [低][WGSL][検証] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/vit_patch_embed.wgsl`（34行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1874.1 [低][WebGPU] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1874.1.1 [低][WGSL] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1874.1.2 [低][WebGPU] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1874.2 [低][WGSL] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1874.2.1 [低][WGSL] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1874.2.2 [低][WebGPU] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1874.3 [低][検証] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1874.3.1 [低][テスト] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1874.3.2 [低][CI] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1875 [低][WebGPU][検証] `src/runtime/shaders/wgsl-bundle.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl-bundle.ts`（25行・履歴12コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

#### T1875.1 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1875.1.1 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1875.1.2 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1875.2 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1875.2.1 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1875.2.2 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1875.3 [低][検証] `src/runtime/shaders/wgsl-bundle.ts` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1875.3.1 [低][テスト] `src/runtime/shaders/wgsl-bundle.ts` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1875.3.2 [低][CI] `src/runtime/shaders/wgsl-bundle.ts` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1894 [低][WebGPU][WGSL] WGSL コード生成時のインデント・行番号コメント付与による `naga`/Dawn エラー行特定の迅速化 — 状態: **未着手**
- 背景: 生成シェーダのデバッグ効率を上げる。

#### T1894.1 [低][WebGPU] `naga` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1894.1.1 [低][WGSL] `naga` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1894.1.2 [低][WebGPU] `naga` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1894.2 [低][WGSL] `naga` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1894.2.1 [低][WGSL] `naga` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1894.2.2 [低][WebGPU] `naga` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1894.3 [低][検証] `naga` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1894.3.1 [低][テスト] `naga` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1894.3.2 [低][CI] `naga` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘルパ関数・未使用バインディング宣言を自動検出する静的チェック追加 — 状態: **未着手**
- 背景: シェーダコンパイル時間とバイナリサイズを削減する。

#### T1895.1 [低][WebGPU] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1895.1.1 [低][WGSL] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1895.1.2 [低][WebGPU] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1895.2 [低][WGSL] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1895.2.1 [低][WGSL] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1895.2.2 [低][WebGPU] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1895.3 [低][検証] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1895.3.1 [低][テスト] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1895.3.2 [低][CI] 「### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘル…」 の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1896 [低][WebGPU][性能] GPU 側トークンサンプリング（argmax / top-k）有効時の 4B 読み戻し vs 全語彙 logits 読み戻しの速度差定量化 — 状態: **未着手**
- 背景: 高語彙モデルでの PCIe/メモリ帯域ボトルネックを可視化する。

#### T1896.1 [低][WebGPU] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1896.1.1 [低][WGSL] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1896.1.2 [低][WebGPU] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1896.2 [低][WGSL] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1896.2.1 [低][WGSL] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1896.2.2 [低][WebGPU] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1896.3 [低][検証] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1896.3.1 [低][テスト] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1896.3.2 [低][CI] 「### T1896 [低][WebGPU][性能] GPU 側トークンサンプリン…」 の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェーダ全種（int8 / int6 / Q4_K / Q6_K / ternary / binary / MXFP4）の単体数値一致表自動生成 — 状態: **未着手**
- 背景: 全量子化形式の GPU 精度を一望できるようにする。

#### T1897.1 [低][WebGPU] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1897.1.1 [低][WGSL] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1897.1.2 [低][WebGPU] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1897.2 [低][WGSL] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1897.2.1 [低][WGSL] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1897.2.2 [低][WebGPU] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1897.3 [低][検証] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1897.3.1 [低][テスト] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1897.3.2 [低][CI] 「### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェ…」 の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1899 [低][WebGPU][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の差分サイズ監視とビルド時自動チェックの高速化 — 状態: **未着手**
- 背景: WGSL モジュール増加に伴うビルド負荷を抑える。

#### T1899.1 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1899.1.1 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1899.1.2 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1899.2 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1899.2.1 [低][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1899.2.2 [低][WebGPU] `src/runtime/shaders/wgsl-bundle.ts` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1899.3 [低][検証] `src/runtime/shaders/wgsl-bundle.ts` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1899.3.1 [低][テスト] `src/runtime/shaders/wgsl-bundle.ts` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1899.3.2 [低][CI] `src/runtime/shaders/wgsl-bundle.ts` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1900 [低][WebGPU][ドキュメント] `docs/notes/adding/shaders.md` に `naga` 検証・`GPUPipelineLayout` 共有・ストレージポインタ禁止規約を追記 — 状態: **未着手**
- 背景: 今後のシェーダ追加で同じミスを繰り返さないようにする。

#### T1900.1 [低][WebGPU] `docs/notes/adding/shaders.md` の仕様・バインドレイアウト・境界条件棚卸し — 状態: **未着手**
##### T1900.1.1 [低][WGSL] `docs/notes/adding/shaders.md` のバインドグループ・uniform 16B 整列・`layout` 共有整合・非倍数次元エッジケース洗い出し — 状態: **未着手**
##### T1900.1.2 [低][WebGPU] `docs/notes/adding/shaders.md` の f16 上限・ワークグループ共有メモリ・エラー境界（`device.lost` / OOM）要件定義 — 状態: **未着手**

#### T1900.2 [低][WGSL] `docs/notes/adding/shaders.md` の実装改修・シェーダ最適化と CPU フォールバック整合 — 状態: **未着手**
##### T1900.2.1 [低][WGSL] `docs/notes/adding/shaders.md` の WGSL / WebGPU パイプライン実装更新および `python3 scripts/build_wgsl.py` 同期 — 状態: **未着手**
##### T1900.2.2 [低][WebGPU] `docs/notes/adding/shaders.md` の失敗時フォールバック・バッファ解放・リソースリーク防止組み込み — 状態: **未着手**

#### T1900.3 [低][検証] `docs/notes/adding/shaders.md` の `naga`・Dawn・数値一致回帰テスト固定 — 状態: **未着手**
##### T1900.3.1 [低][テスト] `docs/notes/adding/shaders.md` の `validate_wgsl.ts`（`naga` 0エラー）および契約テスト追加・通過確認 — 状態: **未着手**
##### T1900.3.2 [低][CI] `docs/notes/adding/shaders.md` の CPU リファレンス数値一致・`gpu-prompt.yml` / `tests.yml` 通過確認 — 状態: **未着手**

### T1901 [低][WASM][カーネル] `kernels/binary.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/binary.ts`（22行・履歴5コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1901.1 [低][WASM] `kernels/binary.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1901.1.1 [低][WASM] `kernels/binary.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1901.1.2 [低][性能] `kernels/binary.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1901.2 [低][WASM] `kernels/binary.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1901.2.1 [低][WASM] `kernels/binary.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1901.2.2 [低][性能] `kernels/binary.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1901.3 [低][検証] `kernels/binary.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1901.3.1 [低][テスト] `kernels/binary.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1901.3.2 [低][ベンチマーク] `kernels/binary.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1902 [低][WASM][カーネル] `kernels/blocks/mxfp4.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks/mxfp4.ts`（77行・履歴1コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1902.1 [低][WASM] `kernels/blocks/mxfp4.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1902.1.1 [低][WASM] `kernels/blocks/mxfp4.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1902.1.2 [低][性能] `kernels/blocks/mxfp4.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1902.2 [低][WASM] `kernels/blocks/mxfp4.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1902.2.1 [低][WASM] `kernels/blocks/mxfp4.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1902.2.2 [低][性能] `kernels/blocks/mxfp4.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1902.3 [低][検証] `kernels/blocks/mxfp4.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1902.3.1 [低][テスト] `kernels/blocks/mxfp4.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1902.3.2 [低][ベンチマーク] `kernels/blocks/mxfp4.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1903 [低][WASM][カーネル] `kernels/blocks/row.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks/row.ts`（77行・履歴5コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1903.1 [低][WASM] `kernels/blocks/row.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1903.1.1 [低][WASM] `kernels/blocks/row.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1903.1.2 [低][性能] `kernels/blocks/row.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1903.2 [低][WASM] `kernels/blocks/row.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1903.2.1 [低][WASM] `kernels/blocks/row.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1903.2.2 [低][性能] `kernels/blocks/row.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1903.3 [低][検証] `kernels/blocks/row.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1903.3.1 [低][テスト] `kernels/blocks/row.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1903.3.2 [低][ベンチマーク] `kernels/blocks/row.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1905 [低][WASM][カーネル] `kernels/blocks/token.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks/token.ts`（177行・履歴8コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1905.1 [低][WASM] `kernels/blocks/token.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1905.1.1 [低][WASM] `kernels/blocks/token.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1905.1.2 [低][性能] `kernels/blocks/token.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1905.2 [低][WASM] `kernels/blocks/token.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1905.2.1 [低][WASM] `kernels/blocks/token.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1905.2.2 [低][性能] `kernels/blocks/token.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1905.3 [低][検証] `kernels/blocks/token.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1905.3.1 [低][テスト] `kernels/blocks/token.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1905.3.2 [低][ベンチマーク] `kernels/blocks/token.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1906 [低][WASM][カーネル] `kernels/blocks/token_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks/token_relaxed.ts`（8行・履歴1コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1906.1 [低][WASM] `kernels/blocks/token_relaxed.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1906.1.1 [低][WASM] `kernels/blocks/token_relaxed.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1906.1.2 [低][性能] `kernels/blocks/token_relaxed.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1906.2 [低][WASM] `kernels/blocks/token_relaxed.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1906.2.1 [低][WASM] `kernels/blocks/token_relaxed.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1906.2.2 [低][性能] `kernels/blocks/token_relaxed.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1906.3 [低][検証] `kernels/blocks/token_relaxed.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1906.3.1 [低][テスト] `kernels/blocks/token_relaxed.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1906.3.2 [低][ベンチマーク] `kernels/blocks/token_relaxed.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1908 [低][WASM][カーネル] `kernels/blocks.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks.ts`（14行・履歴6コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1908.1 [低][WASM] `kernels/blocks.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1908.1.1 [低][WASM] `kernels/blocks.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1908.1.2 [低][性能] `kernels/blocks.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1908.2 [低][WASM] `kernels/blocks.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1908.2.1 [低][WASM] `kernels/blocks.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1908.2.2 [低][性能] `kernels/blocks.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1908.3 [低][検証] `kernels/blocks.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1908.3.1 [低][テスト] `kernels/blocks.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1908.3.2 [低][ベンチマーク] `kernels/blocks.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1909 [低][WASM][カーネル] `kernels/blocks_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks_relaxed.ts`（7行・履歴5コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1909.1 [低][WASM] `kernels/blocks_relaxed.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1909.1.1 [低][WASM] `kernels/blocks_relaxed.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1909.1.2 [低][性能] `kernels/blocks_relaxed.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1909.2 [低][WASM] `kernels/blocks_relaxed.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1909.2.1 [低][WASM] `kernels/blocks_relaxed.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1909.2.2 [低][性能] `kernels/blocks_relaxed.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1909.3 [低][検証] `kernels/blocks_relaxed.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1909.3.1 [低][テスト] `kernels/blocks_relaxed.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1909.3.2 [低][ベンチマーク] `kernels/blocks_relaxed.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1911 [低][WASM][カーネル] `kernels/ceilings.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/ceilings.ts`（50行・履歴5コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1911.1 [低][WASM] `kernels/ceilings.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1911.1.1 [低][WASM] `kernels/ceilings.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1911.1.2 [低][性能] `kernels/ceilings.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1911.2 [低][WASM] `kernels/ceilings.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1911.2.1 [低][WASM] `kernels/ceilings.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1911.2.2 [低][性能] `kernels/ceilings.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1911.3 [低][検証] `kernels/ceilings.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1911.3.1 [低][テスト] `kernels/ceilings.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1911.3.2 [低][ベンチマーク] `kernels/ceilings.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1912 [低][WASM][カーネル] `kernels/ceilings_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/ceilings_relaxed.ts`（52行・履歴5コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1912.1 [低][WASM] `kernels/ceilings_relaxed.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1912.1.1 [低][WASM] `kernels/ceilings_relaxed.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1912.1.2 [低][性能] `kernels/ceilings_relaxed.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1912.2 [低][WASM] `kernels/ceilings_relaxed.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1912.2.1 [低][WASM] `kernels/ceilings_relaxed.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1912.2.2 [低][性能] `kernels/ceilings_relaxed.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1912.3 [低][検証] `kernels/ceilings_relaxed.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1912.3.1 [低][テスト] `kernels/ceilings_relaxed.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1912.3.2 [低][ベンチマーク] `kernels/ceilings_relaxed.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1915 [低][WASM][カーネル] `kernels/kernel/halves.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/halves.ts`（124行・履歴9コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1915.1 [低][WASM] `kernels/kernel/halves.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1915.1.1 [低][WASM] `kernels/kernel/halves.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1915.1.2 [低][性能] `kernels/kernel/halves.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1915.2 [低][WASM] `kernels/kernel/halves.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1915.2.1 [低][WASM] `kernels/kernel/halves.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1915.2.2 [低][性能] `kernels/kernel/halves.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1915.3 [低][検証] `kernels/kernel/halves.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1915.3.1 [低][テスト] `kernels/kernel/halves.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1915.3.2 [低][ベンチマーク] `kernels/kernel/halves.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1916 [低][WASM][カーネル] `kernels/kernel/math.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/math.ts`（91行・履歴6コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1916.1 [低][WASM] `kernels/kernel/math.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1916.1.1 [低][WASM] `kernels/kernel/math.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1916.1.2 [低][性能] `kernels/kernel/math.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1916.2 [低][WASM] `kernels/kernel/math.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1916.2.1 [低][WASM] `kernels/kernel/math.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1916.2.2 [低][性能] `kernels/kernel/math.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1916.3 [低][検証] `kernels/kernel/math.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1916.3.1 [低][テスト] `kernels/kernel/math.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1916.3.2 [低][ベンチマーク] `kernels/kernel/math.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1918 [低][WASM][カーネル] `kernels/kernel/nextgen.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/nextgen.ts`（130行・履歴1コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1918.1 [低][WASM] `kernels/kernel/nextgen.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1918.1.1 [低][WASM] `kernels/kernel/nextgen.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1918.1.2 [低][性能] `kernels/kernel/nextgen.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1918.2 [低][WASM] `kernels/kernel/nextgen.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1918.2.1 [低][WASM] `kernels/kernel/nextgen.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1918.2.2 [低][性能] `kernels/kernel/nextgen.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1918.3 [低][検証] `kernels/kernel/nextgen.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1918.3.1 [低][テスト] `kernels/kernel/nextgen.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1918.3.2 [低][ベンチマーク] `kernels/kernel/nextgen.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1924 [低][WASM][カーネル] `kernels/relaxed/dots.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/relaxed/dots.ts`（11行・履歴3コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1924.1 [低][WASM] `kernels/relaxed/dots.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1924.1.1 [低][WASM] `kernels/relaxed/dots.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1924.1.2 [低][性能] `kernels/relaxed/dots.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1924.2 [低][WASM] `kernels/relaxed/dots.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1924.2.1 [低][WASM] `kernels/relaxed/dots.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1924.2.2 [低][性能] `kernels/relaxed/dots.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1924.3 [低][検証] `kernels/relaxed/dots.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1924.3.1 [低][テスト] `kernels/relaxed/dots.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1924.3.2 [低][ベンチマーク] `kernels/relaxed/dots.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1925 [低][WASM][カーネル] `kernels/relaxed/int8.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/relaxed/int8.ts`（166行・履歴3コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1925.1 [低][WASM] `kernels/relaxed/int8.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1925.1.1 [低][WASM] `kernels/relaxed/int8.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1925.1.2 [低][性能] `kernels/relaxed/int8.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1925.2 [低][WASM] `kernels/relaxed/int8.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1925.2.1 [低][WASM] `kernels/relaxed/int8.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1925.2.2 [低][性能] `kernels/relaxed/int8.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1925.3 [低][検証] `kernels/relaxed/int8.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1925.3.1 [低][テスト] `kernels/relaxed/int8.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1925.3.2 [低][ベンチマーク] `kernels/relaxed/int8.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1926 [低][WASM][カーネル] `kernels/relaxed/signs.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/relaxed/signs.ts`（172行・履歴3コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1926.1 [低][WASM] `kernels/relaxed/signs.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1926.1.1 [低][WASM] `kernels/relaxed/signs.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1926.1.2 [低][性能] `kernels/relaxed/signs.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1926.2 [低][WASM] `kernels/relaxed/signs.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1926.2.1 [低][WASM] `kernels/relaxed/signs.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1926.2.2 [低][性能] `kernels/relaxed/signs.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1926.3 [低][検証] `kernels/relaxed/signs.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1926.3.1 [低][テスト] `kernels/relaxed/signs.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1926.3.2 [低][ベンチマーク] `kernels/relaxed/signs.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1927 [低][WASM][カーネル] `kernels/relaxed/six.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/relaxed/six.ts`（39行・履歴2コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1927.1 [低][WASM] `kernels/relaxed/six.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1927.1.1 [低][WASM] `kernels/relaxed/six.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1927.1.2 [低][性能] `kernels/relaxed/six.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1927.2 [低][WASM] `kernels/relaxed/six.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1927.2.1 [低][WASM] `kernels/relaxed/six.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1927.2.2 [低][性能] `kernels/relaxed/six.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1927.3 [低][検証] `kernels/relaxed/six.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1927.3.1 [低][テスト] `kernels/relaxed/six.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1927.3.2 [低][ベンチマーク] `kernels/relaxed/six.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1928 [低][WASM][カーネル] `kernels/signs.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/signs.ts`（40行・履歴2コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1928.1 [低][WASM] `kernels/signs.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1928.1.1 [低][WASM] `kernels/signs.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1928.1.2 [低][性能] `kernels/signs.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1928.2 [低][WASM] `kernels/signs.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1928.2.1 [低][WASM] `kernels/signs.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1928.2.2 [低][性能] `kernels/signs.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1928.3 [低][検証] `kernels/signs.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1928.3.1 [低][テスト] `kernels/signs.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1928.3.2 [低][ベンチマーク] `kernels/signs.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1929 [低][WASM][カーネル] `kernels/six.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/six.ts`（31行・履歴8コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1929.1 [低][WASM] `kernels/six.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1929.1.1 [低][WASM] `kernels/six.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1929.1.2 [低][性能] `kernels/six.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1929.2 [低][WASM] `kernels/six.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1929.2.1 [低][WASM] `kernels/six.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1929.2.2 [低][性能] `kernels/six.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1929.3 [低][検証] `kernels/six.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1929.3.1 [低][テスト] `kernels/six.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1929.3.2 [低][ベンチマーク] `kernels/six.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1930 [低][WASM][カーネル] `kernels/ternary.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/ternary.ts`（43行・履歴12コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1930.1 [低][WASM] `kernels/ternary.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1930.1.1 [低][WASM] `kernels/ternary.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1930.1.2 [低][性能] `kernels/ternary.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1930.2 [低][WASM] `kernels/ternary.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1930.2.1 [低][WASM] `kernels/ternary.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1930.2.2 [低][性能] `kernels/ternary.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1930.3 [低][検証] `kernels/ternary.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1930.3.1 [低][テスト] `kernels/ternary.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1930.3.2 [低][ベンチマーク] `kernels/ternary.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1931 [低][WASM][カーネル] `kernels/wasm64.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/wasm64.ts`（29行・履歴1コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

#### T1931.1 [低][WASM] `kernels/wasm64.ts` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1931.1.1 [低][WASM] `kernels/wasm64.ts` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1931.1.2 [低][性能] `kernels/wasm64.ts` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1931.2 [低][WASM] `kernels/wasm64.ts` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1931.2.1 [低][WASM] `kernels/wasm64.ts` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1931.2.2 [低][性能] `kernels/wasm64.ts` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1931.3 [低][検証] `kernels/wasm64.ts` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1931.3.1 [低][テスト] `kernels/wasm64.ts` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1931.3.2 [低][ベンチマーク] `kernels/wasm64.ts` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1981 [低][WASM][性能] WASM カーネル内での 64-bit 整数除算・剰余のシフト/ビットマスク置換によるループ高速化棚卸し — 状態: **未着手**
- 背景: ホットループ内の重い除算命令を排除する。

#### T1981.1 [低][WASM] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1981.1.1 [低][WASM] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1981.1.2 [低][性能] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1981.2 [低][WASM] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1981.2.1 [低][WASM] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1981.2.2 [低][性能] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1981.3 [低][検証] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1981.3.1 [低][テスト] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1981.3.2 [低][ベンチマーク] 「### T1981 [低][WASM][性能] WASM カーネル内での 64-…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1982 [低][WASM][性能] WASM `memory.copy` / `memory.fill` バルクメモリ命令の有効化確認とクリア処理高速化 — 状態: **未着手**
- 背景: KV キャッシュやワーク領域初期化を高速化する。

#### T1982.1 [低][WASM] `memory.copy` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1982.1.1 [低][WASM] `memory.copy` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1982.1.2 [低][性能] `memory.copy` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1982.2 [低][WASM] `memory.copy` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1982.2.1 [低][WASM] `memory.copy` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1982.2.2 [低][性能] `memory.copy` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1982.3 [低][検証] `memory.copy` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1982.3.1 [低][テスト] `memory.copy` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1982.3.2 [低][ベンチマーク] `memory.copy` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1983 [低][WASM][性能] WASM SIMD ロード/ストアのアライメントヒント明示化による ARM NEON / x86 AVX 翻訳効率向上検証 — 状態: **未着手**
- 背景: ブラウザ JIT（V8 TurboFan / SpiderMonkey / JavaScriptCore）の生成コード品質を高める。

#### T1983.1 [低][WASM] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1983.1.1 [低][WASM] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1983.1.2 [低][性能] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1983.2 [低][WASM] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1983.2.1 [低][WASM] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1983.2.2 [低][性能] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1983.3 [低][検証] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1983.3.1 [低][テスト] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1983.3.2 [低][ベンチマーク] 「### T1983 [低][WASM][性能] WASM SIMD ロード/スト…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1984 [低][WASM][テスト] Chrome V8 / Firefox SpiderMonkey / Safari JSC の 3 エンジン間での WASM SIMD 演算結果ビット一致度計測 — 状態: **未着手**
- 背景: エンジン差による微細ドリフトを把握する。

#### T1984.1 [低][WASM] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1984.1.1 [低][WASM] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1984.1.2 [低][性能] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1984.2 [低][WASM] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1984.2.1 [低][WASM] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1984.2.2 [低][性能] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1984.3 [低][検証] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1984.3.1 [低][テスト] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1984.3.2 [低][ベンチマーク] 「### T1984 [低][WASM][テスト] Chrome V8 / Fir…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1985 [低][WASM][テスト] ネイティブ `simdkernel.so` と WASM `simdkernel_plain.wasm` の全関数出力一致回帰テスト — 状態: **未着手**
- 背景: ローカル Python 高速テストとブラウザ本番 WASM の乖離を防ぐ。

#### T1985.1 [低][WASM] `simdkernel.so` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1985.1.1 [低][WASM] `simdkernel.so` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1985.1.2 [低][性能] `simdkernel.so` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1985.2 [低][WASM] `simdkernel.so` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1985.2.1 [低][WASM] `simdkernel.so` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1985.2.2 [低][性能] `simdkernel.so` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1985.3 [低][検証] `simdkernel.so` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1985.3.1 [低][テスト] `simdkernel.so` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1985.3.2 [低][ベンチマーク] `simdkernel.so` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一時領域）のオフセット重なり検出アサーション（デバッグビルド用）追加 — 状態: **未着手**
- 背景: メモリレイアウト計算ミスを即座に検出できるようにする。

#### T1986.1 [低][WASM] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1986.1.1 [低][WASM] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1986.1.2 [低][性能] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1986.2 [低][WASM] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1986.2.1 [低][WASM] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1986.2.2 [低][性能] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1986.3 [低][検証] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1986.3.1 [低][テスト] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1986.3.2 [低][ベンチマーク] 「### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバッファ（TLS 相当）のキャッシュライン偽共有（64B パディング）対策検証 — 状態: **未着手**
- 背景: マルチスレッド推論でのスケーラビリティ低下を防ぐ。

#### T1987.1 [低][WASM] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1987.1.1 [低][WASM] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1987.1.2 [低][性能] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1987.2 [低][WASM] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1987.2.1 [低][WASM] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1987.2.2 [低][性能] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1987.3 [低][検証] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1987.3.1 [低][テスト] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1987.3.2 [低][ベンチマーク] 「### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバ…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1988 [低][WASM][性能] WASM `ceilings` 計測の L1/L2/L3/DRAM 階層別帯域カーブ出力追加 — 状態: **未着手**
- 背景: 端末のキャッシュ階層特性を `/benchmark/` で可視化する。

#### T1988.1 [低][WASM] `ceilings` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1988.1.1 [低][WASM] `ceilings` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1988.1.2 [低][性能] `ceilings` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1988.2 [低][WASM] `ceilings` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1988.2.1 [低][WASM] `ceilings` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1988.2.2 [低][性能] `ceilings` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1988.3 [低][検証] `ceilings` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1988.3.1 [低][テスト] `ceilings` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1988.3.2 [低][ベンチマーク] `ceilings` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1989 [低][WASM][保守] AssemblyScript ソースの共通型・定数ヘッダ整理と重複ヘルパ削減 — 状態: **未着手**
- 背景: 31 カーネルファイルの保守性を高める。

#### T1989.1 [低][WASM] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1989.1.1 [低][WASM] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1989.1.2 [低][性能] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1989.2 [低][WASM] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1989.2.1 [低][WASM] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1989.2.2 [低][性能] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1989.3 [低][検証] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1989.3.1 [低][テスト] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1989.3.2 [低][ベンチマーク] 「### T1989 [低][WASM][保守] AssemblyScript ソ…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマークの回帰しきい値（前回比 -15% 警告）設定 — 状態: **未着手**
- 背景: 無意識の速度劣化をローカル・CI で検知する。

#### T1990.1 [低][WASM] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1990.1.1 [低][WASM] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1990.1.2 [低][性能] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1990.2 [低][WASM] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1990.2.1 [低][WASM] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1990.2.2 [低][性能] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1990.3 [低][検証] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1990.3.1 [低][テスト] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1990.3.2 [低][ベンチマーク] 「### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマ…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1991 [低][WASM][安定性] WASM `WebAssembly.instantiateStreaming` 失敗時（MIME タイプ不備サーバ）の `ArrayBuffer` フォールバック検証 — 状態: **未着手**
- 背景: ローカル簡易 HTTP サーバ等でも確実に起動できるようにする。

#### T1991.1 [低][WASM] `WebAssembly.instantiateStreaming` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1991.1.1 [低][WASM] `WebAssembly.instantiateStreaming` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1991.1.2 [低][性能] `WebAssembly.instantiateStreaming` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1991.2 [低][WASM] `WebAssembly.instantiateStreaming` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1991.2.1 [低][WASM] `WebAssembly.instantiateStreaming` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1991.2.2 [低][性能] `WebAssembly.instantiateStreaming` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1991.3 [低][検証] `WebAssembly.instantiateStreaming` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1991.3.1 [低][テスト] `WebAssembly.instantiateStreaming` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1991.3.2 [低][ベンチマーク] `WebAssembly.instantiateStreaming` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1992 [低][WASM][性能] WASM 量子化デコードテーブル（ルックアップ表）の静的データ領域配置最適化とキャッシュ局所性確認 — 状態: **未着手**
- 背景: IQ 系テーブル参照のキャッシュミスを減らす。

#### T1992.1 [低][WASM] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1992.1.1 [低][WASM] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1992.1.2 [低][性能] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1992.2 [低][WASM] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1992.2.1 [低][WASM] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1992.2.2 [低][性能] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1992.3 [低][検証] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1992.3.1 [低][テスト] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1992.3.2 [低][ベンチマーク] 「### T1992 [低][WASM][性能] WASM 量子化デコードテーブル…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1993 [低][WASM][精度] WASM サンプリングの極小温度（`temperature = 1e-6`）時のオーバーフロー回避（greedy 切替）検証 — 状態: **未着手**
- 背景: 極低温設定での NaN 出力を防ぐ。

#### T1993.1 [低][WASM] `temperature = 1e-6` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1993.1.1 [低][WASM] `temperature = 1e-6` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1993.1.2 [低][性能] `temperature = 1e-6` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1993.2 [低][WASM] `temperature = 1e-6` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1993.2.1 [低][WASM] `temperature = 1e-6` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1993.2.2 [低][性能] `temperature = 1e-6` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1993.3 [低][検証] `temperature = 1e-6` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1993.3.1 [低][テスト] `temperature = 1e-6` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1993.3.2 [低][ベンチマーク] `temperature = 1e-6` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1994 [低][WASM][精度] WASM サンプリングの全トークン `-Infinity` マスク（文法制約矛盾）時の安全フォールバック検証 — 状態: **未着手**
- 背景: 異常制約下でも無限ループやクラッシュを起こさないようにする。

#### T1994.1 [低][WASM] `-Infinity` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1994.1.1 [低][WASM] `-Infinity` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1994.1.2 [低][性能] `-Infinity` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1994.2 [低][WASM] `-Infinity` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1994.2.1 [低][WASM] `-Infinity` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1994.2.2 [低][性能] `-Infinity` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1994.3 [低][検証] `-Infinity` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1994.3.1 [低][テスト] `-Infinity` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1994.3.2 [低][ベンチマーク] `-Infinity` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1995 [低][WASM][性能] WASM プロンプト事前充填のバッチサイズ（16 / 32 / 64）別 ARM64・x86_64 速度プロファイル更新 — 状態: **未着手**
- 背景: 最適ブロックサイズ設定の根拠を最新化する。

#### T1995.1 [低][WASM] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1995.1.1 [低][WASM] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1995.1.2 [低][性能] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1995.2 [低][WASM] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1995.2.1 [低][WASM] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1995.2.2 [低][性能] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1995.3 [低][検証] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1995.3.1 [低][テスト] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1995.3.2 [低][ベンチマーク] 「### T1995 [低][WASM][性能] WASM プロンプト事前充填のバ…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1996 [低][WASM][ビルド] `kernels/build.py` の並列ビルド対応によるローカル全 21 バイナリ再生成時間短縮 — 状態: **未着手**
- 背景: カーネル開発時のビルド待ち時間を削る。

#### T1996.1 [低][WASM] `kernels/build.py` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1996.1.1 [低][WASM] `kernels/build.py` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1996.1.2 [低][性能] `kernels/build.py` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1996.2 [低][WASM] `kernels/build.py` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1996.2.1 [低][WASM] `kernels/build.py` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1996.2.2 [低][性能] `kernels/build.py` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1996.3 [低][検証] `kernels/build.py` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1996.3.1 [低][テスト] `kernels/build.py` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1996.3.2 [低][ベンチマーク] `kernels/build.py` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1997 [低][WASM][テスト] WASM メモリ確保失敗時の JS 側クリーンアップと再試行可能性（別小型モデルへの切替）テスト — 状態: **未着手**
- 背景: 1 度の OOM 後にタブ全体が壊れないことを保証する。

#### T1997.1 [低][WASM] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1997.1.1 [低][WASM] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1997.1.2 [低][性能] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1997.2 [低][WASM] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1997.2.1 [低][WASM] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1997.2.2 [低][性能] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1997.3 [低][検証] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1997.3.1 [低][テスト] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1997.3.2 [低][ベンチマーク] 「### T1997 [低][WASM][テスト] WASM メモリ確保失敗時…」 の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1998 [低][WASM][保守] `tests/kernels/` と `tests/kernels-browser/` の重複テストケース整理と網羅表作成 — 状態: **未着手**
- 背景: テスト保守コストを下げる。

#### T1998.1 [低][WASM] `tests/kernels/` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1998.1.1 [低][WASM] `tests/kernels/` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1998.1.2 [低][性能] `tests/kernels/` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1998.2 [低][WASM] `tests/kernels/` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1998.2.1 [低][WASM] `tests/kernels/` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1998.2.2 [低][性能] `tests/kernels/` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1998.3 [低][検証] `tests/kernels/` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1998.3.1 [低][テスト] `tests/kernels/` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1998.3.2 [低][ベンチマーク] `tests/kernels/` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T1999 [低][WASM][ドキュメント] `docs/notes/adding/kernel.md` に WASM64・`wasm-opt` 予算・Relaxed SIMD 対称テスト手順を追記 — 状態: **未着手**
- 背景: 新カーネル追加ガイドを最新化する。

#### T1999.1 [低][WASM] `docs/notes/adding/kernel.md` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T1999.1.1 [低][WASM] `docs/notes/adding/kernel.md` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T1999.1.2 [低][性能] `docs/notes/adding/kernel.md` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T1999.2 [低][WASM] `docs/notes/adding/kernel.md` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T1999.2.1 [低][WASM] `docs/notes/adding/kernel.md` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T1999.2.2 [低][性能] `docs/notes/adding/kernel.md` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T1999.3 [低][検証] `docs/notes/adding/kernel.md` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T1999.3.1 [低][テスト] `docs/notes/adding/kernel.md` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T1999.3.2 [低][ベンチマーク] `docs/notes/adding/kernel.md` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T2000 [低][WASM][検証] 全 21 WASM バイナリの `wasm-validate`（wabt / wasm-tools）完全準拠チェックを CI に追加 — 状態: **未着手**
- 背景: 仕様違反バイナリの生成を確実に防ぐ。

#### T2000.1 [低][WASM] `wasm-validate` の SIMD / Relaxed / WASM64 境界・サイズ予算分析 — 状態: **未着手**
##### T2000.1.1 [低][WASM] `wasm-validate` の 16B アライメント・端数次元・`i64` ポインタ境界（4 GiB 跨ぎ）と Python 参照仕様の照合 — 状態: **未着手**
##### T2000.1.2 [低][性能] `wasm-validate` の現行バイナリサイズ・命令数・メモリアクセスホットスポット計測 — 状態: **未着手**

#### T2000.2 [低][WASM] `wasm-validate` の AssemblyScript 実装改修と 21 バイナリ再ビルド — 状態: **未着手**
##### T2000.2.1 [低][WASM] `wasm-validate` の `plain` / `shared` / `relaxed` / `64` バリアント対称実装および `kernels/build.py` ビルド — 状態: **未着手**
##### T2000.2.2 [低][性能] `wasm-validate` の `wasm-opt` 適用後サイズ予算（`--check-budget`）および決定論的ハッシュ確認 — 状態: **未着手**

#### T2000.3 [低][検証] `wasm-validate` の精度・WASM64・クロスブラウザ回帰テスト固定 — 状態: **未着手**
##### T2000.3.1 [低][テスト] `wasm-validate` の Python 参照値 ULP/相対誤差テストおよび `wasm64-regression-check.ts` 通過確認 — 状態: **未着手**
##### T2000.3.2 [低][ベンチマーク] `wasm-validate` の ARM64 / x86_64 速度回帰ゼロ確認と知見記録 — 状態: **未着手**

### T2002 [低][UI][保守] `src/page/answer.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/answer.ts`（60行・履歴11コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2002.1 [低][UI] `src/page/answer.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2002.1.1 [低][モバイル] `src/page/answer.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2002.1.2 [低][a11y] `src/page/answer.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2002.2 [低][UI] `src/page/answer.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2002.2.1 [低][実装] `src/page/answer.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2002.2.2 [低][i18n] `src/page/answer.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2002.3 [低][検証] `src/page/answer.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2002.3.1 [低][テスト] `src/page/answer.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2002.3.2 [低][ブラウザ] `src/page/answer.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2003 [低][UI][保守] `src/page/asr-panel.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/asr-panel.ts`（198行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2003.1 [低][UI] `src/page/asr-panel.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2003.1.1 [低][モバイル] `src/page/asr-panel.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2003.1.2 [低][a11y] `src/page/asr-panel.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2003.2 [低][UI] `src/page/asr-panel.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2003.2.1 [低][実装] `src/page/asr-panel.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2003.2.2 [低][i18n] `src/page/asr-panel.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2003.3 [低][検証] `src/page/asr-panel.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2003.3.1 [低][テスト] `src/page/asr-panel.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2003.3.2 [低][ブラウザ] `src/page/asr-panel.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2008 [低][UI][保守] `src/page/choosing.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/choosing.ts`（47行・履歴6コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2008.1 [低][UI] `src/page/choosing.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2008.1.1 [低][モバイル] `src/page/choosing.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2008.1.2 [低][a11y] `src/page/choosing.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2008.2 [低][UI] `src/page/choosing.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2008.2.1 [低][実装] `src/page/choosing.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2008.2.2 [低][i18n] `src/page/choosing.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2008.3 [低][検証] `src/page/choosing.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2008.3.1 [低][テスト] `src/page/choosing.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2008.3.2 [低][ブラウザ] `src/page/choosing.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2009 [低][UI][保守] `src/page/code-interpreter.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/code-interpreter.ts`（157行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2009.1 [低][UI] `src/page/code-interpreter.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2009.1.1 [低][モバイル] `src/page/code-interpreter.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2009.1.2 [低][a11y] `src/page/code-interpreter.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2009.2 [低][UI] `src/page/code-interpreter.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2009.2.1 [低][実装] `src/page/code-interpreter.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2009.2.2 [低][i18n] `src/page/code-interpreter.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2009.3 [低][検証] `src/page/code-interpreter.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2009.3.1 [低][テスト] `src/page/code-interpreter.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2009.3.2 [低][ブラウザ] `src/page/code-interpreter.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2010 [低][UI][保守] `src/page/compare.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/compare.ts`（198行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2010.1 [低][UI] `src/page/compare.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2010.1.1 [低][モバイル] `src/page/compare.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2010.1.2 [低][a11y] `src/page/compare.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2010.2 [低][UI] `src/page/compare.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2010.2.1 [低][実装] `src/page/compare.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2010.2.2 [低][i18n] `src/page/compare.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2010.3 [低][検証] `src/page/compare.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2010.3.1 [低][テスト] `src/page/compare.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2010.3.2 [低][ブラウザ] `src/page/compare.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2012 [低][UI][保守] `src/page/components/ModelCard.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/ModelCard.tsx`（176行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2012.1 [低][UI] `src/page/components/ModelCard.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2012.1.1 [低][モバイル] `src/page/components/ModelCard.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2012.1.2 [低][a11y] `src/page/components/ModelCard.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2012.2 [低][UI] `src/page/components/ModelCard.tsx` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2012.2.1 [低][実装] `src/page/components/ModelCard.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2012.2.2 [低][i18n] `src/page/components/ModelCard.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2012.3 [低][検証] `src/page/components/ModelCard.tsx` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2012.3.1 [低][テスト] `src/page/components/ModelCard.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2012.3.2 [低][ブラウザ] `src/page/components/ModelCard.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2013 [低][UI][保守] `src/page/components/ModelDetails.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/ModelDetails.tsx`（144行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2013.1 [低][UI] `src/page/components/ModelDetails.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2013.1.1 [低][モバイル] `src/page/components/ModelDetails.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2013.1.2 [低][a11y] `src/page/components/ModelDetails.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2013.2 [低][UI] `src/page/components/ModelDetails.tsx` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2013.2.1 [低][実装] `src/page/components/ModelDetails.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2013.2.2 [低][i18n] `src/page/components/ModelDetails.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2013.3 [低][検証] `src/page/components/ModelDetails.tsx` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2013.3.1 [低][テスト] `src/page/components/ModelDetails.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2013.3.2 [低][ブラウザ] `src/page/components/ModelDetails.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2016 [低][UI][保守] `src/page/components/OfflineBanner.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/OfflineBanner.tsx`（54行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2016.1 [低][UI] `src/page/components/OfflineBanner.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2016.1.1 [低][モバイル] `src/page/components/OfflineBanner.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2016.1.2 [低][a11y] `src/page/components/OfflineBanner.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2016.2 [低][UI] `src/page/components/OfflineBanner.tsx` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2016.2.1 [低][実装] `src/page/components/OfflineBanner.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2016.2.2 [低][i18n] `src/page/components/OfflineBanner.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2016.3 [低][検証] `src/page/components/OfflineBanner.tsx` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2016.3.1 [低][テスト] `src/page/components/OfflineBanner.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2016.3.2 [低][ブラウザ] `src/page/components/OfflineBanner.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2017 [低][UI][保守] `src/page/components/StatusIndicator.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/StatusIndicator.tsx`（20行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2017.1 [低][UI] `src/page/components/StatusIndicator.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2017.1.1 [低][モバイル] `src/page/components/StatusIndicator.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2017.1.2 [低][a11y] `src/page/components/StatusIndicator.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2017.2 [低][UI] `src/page/components/StatusIndicator.tsx` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2017.2.1 [低][実装] `src/page/components/StatusIndicator.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2017.2.2 [低][i18n] `src/page/components/StatusIndicator.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2017.3 [低][検証] `src/page/components/StatusIndicator.tsx` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2017.3.1 [低][テスト] `src/page/components/StatusIndicator.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2017.3.2 [低][ブラウザ] `src/page/components/StatusIndicator.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2019 [低][UI][保守] `src/page/context-meter.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/context-meter.ts`（80行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2019.1 [低][UI] `src/page/context-meter.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2019.1.1 [低][モバイル] `src/page/context-meter.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2019.1.2 [低][a11y] `src/page/context-meter.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2019.2 [低][UI] `src/page/context-meter.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2019.2.1 [低][実装] `src/page/context-meter.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2019.2.2 [低][i18n] `src/page/context-meter.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2019.3 [低][検証] `src/page/context-meter.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2019.3.1 [低][テスト] `src/page/context-meter.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2019.3.2 [低][ブラウザ] `src/page/context-meter.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2021 [低][UI][保守] `src/page/decide.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/decide.tsx`（0行・履歴7コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2021.1 [低][UI] `src/page/decide.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2021.1.1 [低][モバイル] `src/page/decide.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2021.1.2 [低][a11y] `src/page/decide.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2021.2 [低][UI] `src/page/decide.tsx` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2021.2.1 [低][実装] `src/page/decide.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2021.2.2 [低][i18n] `src/page/decide.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2021.3 [低][検証] `src/page/decide.tsx` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2021.3.1 [低][テスト] `src/page/decide.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2021.3.2 [低][ブラウザ] `src/page/decide.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2022 [低][UI][保守] `src/page/diagnostics.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/diagnostics.ts`（154行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2022.1 [低][UI] `src/page/diagnostics.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2022.1.1 [低][モバイル] `src/page/diagnostics.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2022.1.2 [低][a11y] `src/page/diagnostics.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2022.2 [低][UI] `src/page/diagnostics.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2022.2.1 [低][実装] `src/page/diagnostics.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2022.2.2 [低][i18n] `src/page/diagnostics.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2022.3 [低][検証] `src/page/diagnostics.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2022.3.1 [低][テスト] `src/page/diagnostics.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2022.3.2 [低][ブラウザ] `src/page/diagnostics.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2023 [低][UI][保守] `src/page/dom.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/dom.ts`（30行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2023.1 [低][UI] `src/page/dom.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2023.1.1 [低][モバイル] `src/page/dom.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2023.1.2 [低][a11y] `src/page/dom.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2023.2 [低][UI] `src/page/dom.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2023.2.1 [低][実装] `src/page/dom.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2023.2.2 [低][i18n] `src/page/dom.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2023.3 [低][検証] `src/page/dom.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2023.3.1 [低][テスト] `src/page/dom.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2023.3.2 [低][ブラウザ] `src/page/dom.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2027 [低][UI][保守] `src/page/fields.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/fields.ts`（115行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2027.1 [低][UI] `src/page/fields.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2027.1.1 [低][モバイル] `src/page/fields.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2027.1.2 [低][a11y] `src/page/fields.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2027.2 [低][UI] `src/page/fields.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2027.2.1 [低][実装] `src/page/fields.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2027.2.2 [低][i18n] `src/page/fields.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2027.3 [低][検証] `src/page/fields.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2027.3.1 [低][テスト] `src/page/fields.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2027.3.2 [低][ブラウザ] `src/page/fields.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2028 [低][UI][保守] `src/page/first.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/first.ts`（27行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2028.1 [低][UI] `src/page/first.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2028.1.1 [低][モバイル] `src/page/first.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2028.1.2 [低][a11y] `src/page/first.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2028.2 [低][UI] `src/page/first.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2028.2.1 [低][実装] `src/page/first.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2028.2.2 [低][i18n] `src/page/first.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2028.3 [低][検証] `src/page/first.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2028.3.1 [低][テスト] `src/page/first.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2028.3.2 [低][ブラウザ] `src/page/first.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2030 [低][UI][保守] `src/page/heard.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/heard.ts`（14行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2030.1 [低][UI] `src/page/heard.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2030.1.1 [低][モバイル] `src/page/heard.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2030.1.2 [低][a11y] `src/page/heard.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2030.2 [低][UI] `src/page/heard.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2030.2.1 [低][実装] `src/page/heard.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2030.2.2 [低][i18n] `src/page/heard.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2030.3 [低][検証] `src/page/heard.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2030.3.1 [低][テスト] `src/page/heard.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2030.3.2 [低][ブラウザ] `src/page/heard.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2031 [低][UI][保守] `src/page/hf-mirror.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/hf-mirror.ts`（172行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2031.1 [低][UI] `src/page/hf-mirror.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2031.1.1 [低][モバイル] `src/page/hf-mirror.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2031.1.2 [低][a11y] `src/page/hf-mirror.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2031.2 [低][UI] `src/page/hf-mirror.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2031.2.1 [低][実装] `src/page/hf-mirror.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2031.2.2 [低][i18n] `src/page/hf-mirror.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2031.3 [低][検証] `src/page/hf-mirror.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2031.3.1 [低][テスト] `src/page/hf-mirror.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2031.3.2 [低][ブラウザ] `src/page/hf-mirror.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2035 [低][UI][保守] `src/page/isolation.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/isolation.ts`（102行・履歴11コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2035.1 [低][UI] `src/page/isolation.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2035.1.1 [低][モバイル] `src/page/isolation.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2035.1.2 [低][a11y] `src/page/isolation.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2035.2 [低][UI] `src/page/isolation.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2035.2.1 [低][実装] `src/page/isolation.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2035.2.2 [低][i18n] `src/page/isolation.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2035.3 [低][検証] `src/page/isolation.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2035.3.1 [低][テスト] `src/page/isolation.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2035.3.2 [低][ブラウザ] `src/page/isolation.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2036 [低][UI][保守] `src/page/lines.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/lines.ts`（91行・履歴9コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2036.1 [低][UI] `src/page/lines.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2036.1.1 [低][モバイル] `src/page/lines.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2036.1.2 [低][a11y] `src/page/lines.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2036.2 [低][UI] `src/page/lines.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2036.2.1 [低][実装] `src/page/lines.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2036.2.2 [低][i18n] `src/page/lines.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2036.3 [低][検証] `src/page/lines.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2036.3.1 [低][テスト] `src/page/lines.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2036.3.2 [低][ブラウザ] `src/page/lines.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2038 [低][UI][保守] `src/page/local-loader.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/local-loader.ts`（178行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2038.1 [低][UI] `src/page/local-loader.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2038.1.1 [低][モバイル] `src/page/local-loader.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2038.1.2 [低][a11y] `src/page/local-loader.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2038.2 [低][UI] `src/page/local-loader.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2038.2.1 [低][実装] `src/page/local-loader.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2038.2.2 [低][i18n] `src/page/local-loader.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2038.3 [低][検証] `src/page/local-loader.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2038.3.1 [低][テスト] `src/page/local-loader.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2038.3.2 [低][ブラウザ] `src/page/local-loader.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2039 [低][UI][保守] `src/page/lora.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/lora.ts`（147行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2039.1 [低][UI] `src/page/lora.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2039.1.1 [低][モバイル] `src/page/lora.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2039.1.2 [低][a11y] `src/page/lora.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2039.2 [低][UI] `src/page/lora.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2039.2.1 [低][実装] `src/page/lora.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2039.2.2 [低][i18n] `src/page/lora.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2039.3 [低][検証] `src/page/lora.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2039.3.1 [低][テスト] `src/page/lora.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2039.3.2 [低][ブラウザ] `src/page/lora.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2041 [低][UI][保守] `src/page/markdown-enhance.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/markdown-enhance.ts`（178行・履歴9コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2041.1 [低][UI] `src/page/markdown-enhance.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2041.1.1 [低][モバイル] `src/page/markdown-enhance.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2041.1.2 [低][a11y] `src/page/markdown-enhance.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2041.2 [低][UI] `src/page/markdown-enhance.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2041.2.1 [低][実装] `src/page/markdown-enhance.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2041.2.2 [低][i18n] `src/page/markdown-enhance.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2041.3 [低][検証] `src/page/markdown-enhance.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2041.3.1 [低][テスト] `src/page/markdown-enhance.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2041.3.2 [低][ブラウザ] `src/page/markdown-enhance.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2042 [低][UI][保守] `src/page/markdown.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/markdown.ts`（76行・履歴8コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2042.1 [低][UI] `src/page/markdown.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2042.1.1 [低][モバイル] `src/page/markdown.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2042.1.2 [低][a11y] `src/page/markdown.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2042.2 [低][UI] `src/page/markdown.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2042.2.1 [低][実装] `src/page/markdown.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2042.2.2 [低][i18n] `src/page/markdown.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2042.3 [低][検証] `src/page/markdown.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2042.3.1 [低][テスト] `src/page/markdown.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2042.3.2 [低][ブラウザ] `src/page/markdown.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2045 [低][UI][保守] `src/page/multitab-locks.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/multitab-locks.ts`（164行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2045.1 [低][UI] `src/page/multitab-locks.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2045.1.1 [低][モバイル] `src/page/multitab-locks.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2045.1.2 [低][a11y] `src/page/multitab-locks.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2045.2 [低][UI] `src/page/multitab-locks.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2045.2.1 [低][実装] `src/page/multitab-locks.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2045.2.2 [低][i18n] `src/page/multitab-locks.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2045.3 [低][検証] `src/page/multitab-locks.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2045.3.1 [低][テスト] `src/page/multitab-locks.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2045.3.2 [低][ブラウザ] `src/page/multitab-locks.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2047 [低][UI][保守] `src/page/offline.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/offline.ts`（63行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2047.1 [低][UI] `src/page/offline.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2047.1.1 [低][モバイル] `src/page/offline.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2047.1.2 [低][a11y] `src/page/offline.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2047.2 [低][UI] `src/page/offline.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2047.2.1 [低][実装] `src/page/offline.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2047.2.2 [低][i18n] `src/page/offline.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2047.3 [低][検証] `src/page/offline.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2047.3.1 [低][テスト] `src/page/offline.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2047.3.2 [低][ブラウザ] `src/page/offline.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2049 [低][UI][保守] `src/page/opening.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/opening.ts`（10行・履歴6コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2049.1 [低][UI] `src/page/opening.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2049.1.1 [低][モバイル] `src/page/opening.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2049.1.2 [低][a11y] `src/page/opening.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2049.2 [低][UI] `src/page/opening.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2049.2.1 [低][実装] `src/page/opening.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2049.2.2 [低][i18n] `src/page/opening.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2049.3 [低][検証] `src/page/opening.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2049.3.1 [低][テスト] `src/page/opening.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2049.3.2 [低][ブラウザ] `src/page/opening.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2051 [低][UI][保守] `src/page/parameters.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/parameters.ts`（80行・履歴9コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2051.1 [低][UI] `src/page/parameters.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2051.1.1 [低][モバイル] `src/page/parameters.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2051.1.2 [低][a11y] `src/page/parameters.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2051.2 [低][UI] `src/page/parameters.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2051.2.1 [低][実装] `src/page/parameters.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2051.2.2 [低][i18n] `src/page/parameters.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2051.3 [低][検証] `src/page/parameters.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2051.3.1 [低][テスト] `src/page/parameters.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2051.3.2 [低][ブラウザ] `src/page/parameters.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2052 [低][UI][保守] `src/page/persistence.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/persistence.ts`（111行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2052.1 [低][UI] `src/page/persistence.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2052.1.1 [低][モバイル] `src/page/persistence.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2052.1.2 [低][a11y] `src/page/persistence.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2052.2 [低][UI] `src/page/persistence.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2052.2.1 [低][実装] `src/page/persistence.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2052.2.2 [低][i18n] `src/page/persistence.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2052.3 [低][検証] `src/page/persistence.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2052.3.1 [低][テスト] `src/page/persistence.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2052.3.2 [低][ブラウザ] `src/page/persistence.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2053 [低][UI][保守] `src/page/picker-state.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/picker-state.ts`（86行・履歴3コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2053.1 [低][UI] `src/page/picker-state.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2053.1.1 [低][モバイル] `src/page/picker-state.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2053.1.2 [低][a11y] `src/page/picker-state.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2053.2 [低][UI] `src/page/picker-state.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2053.2.1 [低][実装] `src/page/picker-state.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2053.2.2 [低][i18n] `src/page/picker-state.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2053.3 [低][検証] `src/page/picker-state.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2053.3.1 [低][テスト] `src/page/picker-state.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2053.3.2 [低][ブラウザ] `src/page/picker-state.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2057 [低][UI][保守] `src/page/recovery.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/recovery.ts`（47行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2057.1 [低][UI] `src/page/recovery.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2057.1.1 [低][モバイル] `src/page/recovery.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2057.1.2 [低][a11y] `src/page/recovery.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2057.2 [低][UI] `src/page/recovery.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2057.2.1 [低][実装] `src/page/recovery.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2057.2.2 [低][i18n] `src/page/recovery.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2057.3 [低][検証] `src/page/recovery.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2057.3.1 [低][テスト] `src/page/recovery.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2057.3.2 [低][ブラウザ] `src/page/recovery.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2058 [低][UI][保守] `src/page/remaining.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/remaining.ts`（42行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2058.1 [低][UI] `src/page/remaining.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2058.1.1 [低][モバイル] `src/page/remaining.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2058.1.2 [低][a11y] `src/page/remaining.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2058.2 [低][UI] `src/page/remaining.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2058.2.1 [低][実装] `src/page/remaining.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2058.2.2 [低][i18n] `src/page/remaining.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2058.3 [低][検証] `src/page/remaining.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2058.3.1 [低][テスト] `src/page/remaining.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2058.3.2 [低][ブラウザ] `src/page/remaining.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2062 [低][UI][保守] `src/page/shiki-langs.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/shiki-langs.ts`（27行・履歴3コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2062.1 [低][UI] `src/page/shiki-langs.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2062.1.1 [低][モバイル] `src/page/shiki-langs.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2062.1.2 [低][a11y] `src/page/shiki-langs.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2062.2 [低][UI] `src/page/shiki-langs.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2062.2.1 [低][実装] `src/page/shiki-langs.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2062.2.2 [低][i18n] `src/page/shiki-langs.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2062.3 [低][検証] `src/page/shiki-langs.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2062.3.1 [低][テスト] `src/page/shiki-langs.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2062.3.2 [低][ブラウザ] `src/page/shiki-langs.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2063 [低][UI][保守] `src/page/shortcuts.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/shortcuts.ts`（196行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2063.1 [低][UI] `src/page/shortcuts.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2063.1.1 [低][モバイル] `src/page/shortcuts.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2063.1.2 [低][a11y] `src/page/shortcuts.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2063.2 [低][UI] `src/page/shortcuts.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2063.2.1 [低][実装] `src/page/shortcuts.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2063.2.2 [低][i18n] `src/page/shortcuts.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2063.3 [低][検証] `src/page/shortcuts.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2063.3.1 [低][テスト] `src/page/shortcuts.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2063.3.2 [低][ブラウザ] `src/page/shortcuts.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2064 [低][UI][保守] `src/page/store.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/store.ts`（9行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2064.1 [低][UI] `src/page/store.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2064.1.1 [低][モバイル] `src/page/store.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2064.1.2 [低][a11y] `src/page/store.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2064.2 [低][UI] `src/page/store.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2064.2.1 [低][実装] `src/page/store.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2064.2.2 [低][i18n] `src/page/store.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2064.3 [低][検証] `src/page/store.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2064.3.1 [低][テスト] `src/page/store.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2064.3.2 [低][ブラウザ] `src/page/store.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2067 [低][UI][保守] `src/page/target.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/target.ts`（55行・履歴4コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2067.1 [低][UI] `src/page/target.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2067.1.1 [低][モバイル] `src/page/target.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2067.1.2 [低][a11y] `src/page/target.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2067.2 [低][UI] `src/page/target.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2067.2.1 [低][実装] `src/page/target.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2067.2.2 [低][i18n] `src/page/target.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2067.3 [低][検証] `src/page/target.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2067.3.1 [低][テスト] `src/page/target.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2067.3.2 [低][ブラウザ] `src/page/target.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2068 [低][UI][保守] `src/page/thermal-badge.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/thermal-badge.ts`（34行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2068.1 [低][UI] `src/page/thermal-badge.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2068.1.1 [低][モバイル] `src/page/thermal-badge.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2068.1.2 [低][a11y] `src/page/thermal-badge.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2068.2 [低][UI] `src/page/thermal-badge.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2068.2.1 [低][実装] `src/page/thermal-badge.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2068.2.2 [低][i18n] `src/page/thermal-badge.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2068.3 [低][検証] `src/page/thermal-badge.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2068.3.1 [低][テスト] `src/page/thermal-badge.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2068.3.2 [低][ブラウザ] `src/page/thermal-badge.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2069 [低][UI][保守] `src/page/thought.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/thought.ts`（54行・履歴9コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2069.1 [低][UI] `src/page/thought.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2069.1.1 [低][モバイル] `src/page/thought.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2069.1.2 [低][a11y] `src/page/thought.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2069.2 [低][UI] `src/page/thought.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2069.2.1 [低][実装] `src/page/thought.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2069.2.2 [低][i18n] `src/page/thought.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2069.3 [低][検証] `src/page/thought.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2069.3.1 [低][テスト] `src/page/thought.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2069.3.2 [低][ブラウザ] `src/page/thought.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2070 [低][UI][保守] `src/page/tool-card.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/tool-card.ts`（75行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2070.1 [低][UI] `src/page/tool-card.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2070.1.1 [低][モバイル] `src/page/tool-card.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2070.1.2 [低][a11y] `src/page/tool-card.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2070.2 [低][UI] `src/page/tool-card.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2070.2.1 [低][実装] `src/page/tool-card.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2070.2.2 [低][i18n] `src/page/tool-card.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2070.3 [低][検証] `src/page/tool-card.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2070.3.1 [低][テスト] `src/page/tool-card.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2070.3.2 [低][ブラウザ] `src/page/tool-card.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2071 [低][UI][保守] `src/page/translating.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/translating.ts`（94行・履歴9コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2071.1 [低][UI] `src/page/translating.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2071.1.1 [低][モバイル] `src/page/translating.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2071.1.2 [低][a11y] `src/page/translating.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2071.2 [低][UI] `src/page/translating.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2071.2.1 [低][実装] `src/page/translating.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2071.2.2 [低][i18n] `src/page/translating.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2071.3 [低][検証] `src/page/translating.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2071.3.1 [低][テスト] `src/page/translating.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2071.3.2 [低][ブラウザ] `src/page/translating.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2073 [低][UI][保守] `src/page/wake-guard.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/wake-guard.ts`（134行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2073.1 [低][UI] `src/page/wake-guard.ts` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2073.1.1 [低][モバイル] `src/page/wake-guard.ts` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2073.1.2 [低][a11y] `src/page/wake-guard.ts` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2073.2 [低][UI] `src/page/wake-guard.ts` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2073.2.1 [低][実装] `src/page/wake-guard.ts` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2073.2.2 [低][i18n] `src/page/wake-guard.ts` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2073.3 [低][検証] `src/page/wake-guard.ts` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2073.3.1 [低][テスト] `src/page/wake-guard.ts` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2073.3.2 [低][ブラウザ] `src/page/wake-guard.ts` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2075 [低][カタログ][保守] `src/models/catalog.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/catalog.ts`（65行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2075.1 [低][カタログ] `src/models/catalog.ts` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2075.1.1 [低][検証] `src/models/catalog.ts` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2075.1.2 [低][ライセンス] `src/models/catalog.ts` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2075.2 [低][カタログ] `src/models/catalog.ts` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2075.2.1 [低][Python] `src/models/catalog.ts` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2075.2.2 [低][UI] `src/models/catalog.ts` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2075.3 [低][検証] `src/models/catalog.ts` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2075.3.1 [低][テスト] `src/models/catalog.ts` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2075.3.2 [低][CI] `src/models/catalog.ts` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2076 [低][カタログ][保守] `src/models/filled.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/filled.ts`（35行・履歴3コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2076.1 [低][カタログ] `src/models/filled.ts` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2076.1.1 [低][検証] `src/models/filled.ts` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2076.1.2 [低][ライセンス] `src/models/filled.ts` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2076.2 [低][カタログ] `src/models/filled.ts` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2076.2.1 [低][Python] `src/models/filled.ts` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2076.2.2 [低][UI] `src/models/filled.ts` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2076.3 [低][検証] `src/models/filled.ts` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2076.3.1 [低][テスト] `src/models/filled.ts` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2076.3.2 [低][CI] `src/models/filled.ts` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2079 [低][カタログ][保守] `src/models/listed.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/listed.ts`（50行・履歴6コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2079.1 [低][カタログ] `src/models/listed.ts` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2079.1.1 [低][検証] `src/models/listed.ts` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2079.1.2 [低][ライセンス] `src/models/listed.ts` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2079.2 [低][カタログ] `src/models/listed.ts` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2079.2.1 [低][Python] `src/models/listed.ts` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2079.2.2 [低][UI] `src/models/listed.ts` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2079.3 [低][検証] `src/models/listed.ts` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2079.3.1 [低][テスト] `src/models/listed.ts` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2079.3.2 [低][CI] `src/models/listed.ts` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2082 [低][カタログ][保守] `src/models/sampling.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/sampling.ts`（51行・履歴8コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2082.1 [低][カタログ] `src/models/sampling.ts` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2082.1.1 [低][検証] `src/models/sampling.ts` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2082.1.2 [低][ライセンス] `src/models/sampling.ts` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2082.2 [低][カタログ] `src/models/sampling.ts` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2082.2.1 [低][Python] `src/models/sampling.ts` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2082.2.2 [低][UI] `src/models/sampling.ts` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2082.3 [低][検証] `src/models/sampling.ts` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2082.3.1 [低][テスト] `src/models/sampling.ts` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2082.3.2 [低][CI] `src/models/sampling.ts` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2083 [低][CSS][保守] `src/styles/benchmark.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/benchmark.css`（68行・履歴3コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2083.1 [低][UI] `src/styles/benchmark.css` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2083.1.1 [低][モバイル] `src/styles/benchmark.css` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2083.1.2 [低][a11y] `src/styles/benchmark.css` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2083.2 [低][UI] `src/styles/benchmark.css` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2083.2.1 [低][実装] `src/styles/benchmark.css` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2083.2.2 [低][i18n] `src/styles/benchmark.css` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2083.3 [低][検証] `src/styles/benchmark.css` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2083.3.1 [低][テスト] `src/styles/benchmark.css` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2083.3.2 [低][ブラウザ] `src/styles/benchmark.css` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2085 [低][CSS][保守] `src/styles/decide.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/decide.css`（52行・履歴4コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2085.1 [低][UI] `src/styles/decide.css` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2085.1.1 [低][モバイル] `src/styles/decide.css` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2085.1.2 [低][a11y] `src/styles/decide.css` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2085.2 [低][UI] `src/styles/decide.css` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2085.2.1 [低][実装] `src/styles/decide.css` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2085.2.2 [低][i18n] `src/styles/decide.css` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2085.3 [低][検証] `src/styles/decide.css` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2085.3.1 [低][テスト] `src/styles/decide.css` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2085.3.2 [低][ブラウザ] `src/styles/decide.css` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2087 [低][CSS][保守] `src/styles/picker/detail.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/picker/detail.css`（171行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2087.1 [低][UI] `src/styles/picker/detail.css` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2087.1.1 [低][モバイル] `src/styles/picker/detail.css` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2087.1.2 [低][a11y] `src/styles/picker/detail.css` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2087.2 [低][UI] `src/styles/picker/detail.css` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2087.2.1 [低][実装] `src/styles/picker/detail.css` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2087.2.2 [低][i18n] `src/styles/picker/detail.css` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2087.3 [低][検証] `src/styles/picker/detail.css` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2087.3.1 [低][テスト] `src/styles/picker/detail.css` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2087.3.2 [低][ブラウザ] `src/styles/picker/detail.css` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2090 [低][CSS][保守] `src/styles/picker.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/picker.css`（6行・履歴12コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2090.1 [低][UI] `src/styles/picker.css` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2090.1.1 [低][モバイル] `src/styles/picker.css` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2090.1.2 [低][a11y] `src/styles/picker.css` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2090.2 [低][UI] `src/styles/picker.css` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2090.2.1 [低][実装] `src/styles/picker.css` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2090.2.2 [低][i18n] `src/styles/picker.css` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2090.3 [低][検証] `src/styles/picker.css` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2090.3.1 [低][テスト] `src/styles/picker.css` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2090.3.2 [低][ブラウザ] `src/styles/picker.css` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2091 [低][CSS][保守] `src/styles/tokens.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/tokens.css`（39行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

#### T2091.1 [低][UI] `src/styles/tokens.css` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2091.1.1 [低][モバイル] `src/styles/tokens.css` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2091.1.2 [低][a11y] `src/styles/tokens.css` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2091.2 [低][UI] `src/styles/tokens.css` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2091.2.1 [低][実装] `src/styles/tokens.css` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2091.2.2 [低][i18n] `src/styles/tokens.css` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2091.3 [低][検証] `src/styles/tokens.css` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2091.3.1 [低][テスト] `src/styles/tokens.css` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2091.3.2 [低][ブラウザ] `src/styles/tokens.css` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮小（システム文字サイズ 200% ズーム）時のレイアウト破綻ゼロ検証 — 状態: **未着手**
- 背景: WCAG テキストリサイズ基準を満たす。

#### T2099.1 [低][UI] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2099.1.1 [低][モバイル] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2099.1.2 [低][a11y] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2099.2 [低][UI] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2099.2.1 [低][実装] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2099.2.2 [低][i18n] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2099.3 [低][検証] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2099.3.1 [低][テスト] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2099.3.2 [低][ブラウザ] 「### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2100 [低][UI][テスト] 全 UI コンポーネント（Preact TSX 7 ファイル）の単体レンダリング・イベント契約テスト拡充 — 状態: **未着手**
- 背景: TSX 改修時の DOM 退行を高速検知する。

#### T2100.1 [低][UI] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2100.1.1 [低][モバイル] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2100.1.2 [低][a11y] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2100.2 [低][UI] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2100.2.1 [低][実装] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2100.2.2 [低][i18n] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2100.3 [低][検証] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2100.3.1 [低][テスト] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2100.3.2 [低][ブラウザ] 「### T2100 [低][UI][テスト] 全 UI コンポーネント（Prea…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2195 [低][品質][保守] 未使用の型定義・インターフェース・enum メンバーの自動検出と清掃 — 状態: **未着手**
- 背景: コードベースのノイズを減らす。

#### T2195.1 [低][監査] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の該当箇所全数抽出とリスク分類 — 状態: **未着手**
##### T2195.1.1 [低][分析] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 状態: **未着手**
##### T2195.1.2 [低][設計] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 状態: **未着手**

#### T2195.2 [低][実装] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 のリファクタリング適用とラチェット更新 — 状態: **未着手**
##### T2195.2.1 [低][実装] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 状態: **未着手**
##### T2195.2.2 [低][ゲート] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 状態: **未着手**

#### T2195.3 [低][検証] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の全型チェック・契約テスト・ビルド通過確認 — 状態: **未着手**
##### T2195.3.1 [低][テスト] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 状態: **未着手**
##### T2195.3.2 [低][ビルド] 「### T2195 [低][品質][保守] 未使用の型定義・インターフェース・e…」 の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 状態: **未着手**

### T2196 [低][品質][保守] エラーコード定数表（`src/runtime/failure.ts`）と Python 側エラー種別の 1 対 1 対応テスト — 状態: **未着手**
- 背景: Python/TS 間のエラー分類ドリフトを防ぐ。

#### T2196.1 [低][監査] `src/runtime/failure.ts` の該当箇所全数抽出とリスク分類 — 状態: **未着手**
##### T2196.1.1 [低][分析] `src/runtime/failure.ts` の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 状態: **未着手**
##### T2196.1.2 [低][設計] `src/runtime/failure.ts` の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 状態: **未着手**

#### T2196.2 [低][実装] `src/runtime/failure.ts` のリファクタリング適用とラチェット更新 — 状態: **未着手**
##### T2196.2.1 [低][実装] `src/runtime/failure.ts` の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 状態: **未着手**
##### T2196.2.2 [低][ゲート] `src/runtime/failure.ts` の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 状態: **未着手**

#### T2196.3 [低][検証] `src/runtime/failure.ts` の全型チェック・契約テスト・ビルド通過確認 — 状態: **未着手**
##### T2196.3.1 [低][テスト] `src/runtime/failure.ts` の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 状態: **未着手**
##### T2196.3.2 [低][ビルド] `src/runtime/failure.ts` の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 状態: **未着手**

### T2197 [低][品質][保守] 浮動小数点比較での厳密等号（`===`）と `Number.isFinite` 欠落箇所の静的監査 — 状態: **未着手**
- 背景: NaN 伝播を見逃す比較バグを防ぐ。

#### T2197.1 [低][監査] `===` の該当箇所全数抽出とリスク分類 — 状態: **未着手**
##### T2197.1.1 [低][分析] `===` の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 状態: **未着手**
##### T2197.1.2 [低][設計] `===` の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 状態: **未着手**

#### T2197.2 [低][実装] `===` のリファクタリング適用とラチェット更新 — 状態: **未着手**
##### T2197.2.1 [低][実装] `===` の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 状態: **未着手**
##### T2197.2.2 [低][ゲート] `===` の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 状態: **未着手**

#### T2197.3 [低][検証] `===` の全型チェック・契約テスト・ビルド通過確認 — 状態: **未着手**
##### T2197.3.1 [低][テスト] `===` の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 状態: **未着手**
##### T2197.3.2 [低][ビルド] `===` の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 状態: **未着手**

### T2198 [低][品質][保守] `Object.fromEntries` / 動的キーアクセスに対するプロトタイプ汚染防御（`Object.hasOwn` / `Map` 化）監査 — 状態: **未着手**
- 背景: 外部 JSON / モデルメタデータ読込時の安全性を高める。

#### T2198.1 [低][監査] `Object.fromEntries` の該当箇所全数抽出とリスク分類 — 状態: **未着手**
##### T2198.1.1 [低][分析] `Object.fromEntries` の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 状態: **未着手**
##### T2198.1.2 [低][設計] `Object.fromEntries` の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 状態: **未着手**

#### T2198.2 [低][実装] `Object.fromEntries` のリファクタリング適用とラチェット更新 — 状態: **未着手**
##### T2198.2.1 [低][実装] `Object.fromEntries` の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 状態: **未着手**
##### T2198.2.2 [低][ゲート] `Object.fromEntries` の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 状態: **未着手**

#### T2198.3 [低][検証] `Object.fromEntries` の全型チェック・契約テスト・ビルド通過確認 — 状態: **未着手**
##### T2198.3.1 [低][テスト] `Object.fromEntries` の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 状態: **未着手**
##### T2198.3.2 [低][ビルド] `Object.fromEntries` の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 状態: **未着手**

### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化によるホットパスでの再生成排除監査 — 状態: **未着手**
- 背景: ストリーミング処理中の不要 GC を抑える。

#### T2199.1 [低][監査] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の該当箇所全数抽出とリスク分類 — 状態: **未着手**
##### T2199.1.1 [低][分析] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 状態: **未着手**
##### T2199.1.2 [低][設計] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 状態: **未着手**

#### T2199.2 [低][実装] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 のリファクタリング適用とラチェット更新 — 状態: **未着手**
##### T2199.2.1 [低][実装] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 状態: **未着手**
##### T2199.2.2 [低][ゲート] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 状態: **未着手**

#### T2199.3 [低][検証] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の全型チェック・契約テスト・ビルド通過確認 — 状態: **未着手**
##### T2199.3.1 [低][テスト] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 状態: **未着手**
##### T2199.3.2 [低][ビルド] 「### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化…」 の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 状態: **未着手**

### T2200 [低][品質][保守] 全 `console.log` / `console.debug` 本番残存箇所の監査と診断ログレベル統一 — 状態: **未着手**
- 背景: 本番コンソールノイズを抑え重要警告を見やすくする。

#### T2200.1 [低][監査] `console.log` の該当箇所全数抽出とリスク分類 — 状態: **未着手**
##### T2200.1.1 [低][分析] `console.log` の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 状態: **未着手**
##### T2200.1.2 [低][設計] `console.log` の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 状態: **未着手**

#### T2200.2 [低][実装] `console.log` のリファクタリング適用とラチェット更新 — 状態: **未着手**
##### T2200.2.1 [低][実装] `console.log` の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 状態: **未着手**
##### T2200.2.2 [低][ゲート] `console.log` の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 状態: **未着手**

#### T2200.3 [低][検証] `console.log` の全型チェック・契約テスト・ビルド通過確認 — 状態: **未着手**
##### T2200.3.1 [低][テスト] `console.log` の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 状態: **未着手**
##### T2200.3.2 [低][ビルド] `console.log` の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 状態: **未着手**

### T2367 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/ceilings.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/ceilings.ts`（108行・履歴9コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2367.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/ceilings.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2367.1.1 [低][分析] `src/runtime/benchmark/gpu/ceilings.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2367.1.2 [低][設計] `src/runtime/benchmark/gpu/ceilings.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2367.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/ceilings.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2367.2.1 [低][実装] `src/runtime/benchmark/gpu/ceilings.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2367.2.2 [低][整合] `src/runtime/benchmark/gpu/ceilings.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2367.3 [低][検証] `src/runtime/benchmark/gpu/ceilings.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2367.3.1 [低][テスト] `src/runtime/benchmark/gpu/ceilings.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2367.3.2 [低][CI] `src/runtime/benchmark/gpu/ceilings.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2372 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/halves.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/halves.ts`（87行・履歴8コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2372.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/halves.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2372.1.1 [低][分析] `src/runtime/benchmark/gpu/halves.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2372.1.2 [低][設計] `src/runtime/benchmark/gpu/halves.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2372.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/halves.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2372.2.1 [低][実装] `src/runtime/benchmark/gpu/halves.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2372.2.2 [低][整合] `src/runtime/benchmark/gpu/halves.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2372.3 [低][検証] `src/runtime/benchmark/gpu/halves.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2372.3.1 [低][テスト] `src/runtime/benchmark/gpu/halves.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2372.3.2 [低][CI] `src/runtime/benchmark/gpu/halves.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2375 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/layerparts-types.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/layerparts-types.ts`（88行・履歴3コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2375.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/layerparts-types.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2375.1.1 [低][分析] `src/runtime/benchmark/gpu/layerparts-types.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2375.1.2 [低][設計] `src/runtime/benchmark/gpu/layerparts-types.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2375.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/layerparts-types.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2375.2.1 [低][実装] `src/runtime/benchmark/gpu/layerparts-types.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2375.2.2 [低][整合] `src/runtime/benchmark/gpu/layerparts-types.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2375.3 [低][検証] `src/runtime/benchmark/gpu/layerparts-types.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2375.3.1 [低][テスト] `src/runtime/benchmark/gpu/layerparts-types.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2375.3.2 [低][CI] `src/runtime/benchmark/gpu/layerparts-types.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2377 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/matvec.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/matvec.ts`（196行・履歴10コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2377.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/matvec.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2377.1.1 [低][分析] `src/runtime/benchmark/gpu/matvec.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2377.1.2 [低][設計] `src/runtime/benchmark/gpu/matvec.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2377.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/matvec.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2377.2.1 [低][実装] `src/runtime/benchmark/gpu/matvec.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2377.2.2 [低][整合] `src/runtime/benchmark/gpu/matvec.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2377.3 [低][検証] `src/runtime/benchmark/gpu/matvec.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2377.3.1 [低][テスト] `src/runtime/benchmark/gpu/matvec.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2377.3.2 [低][CI] `src/runtime/benchmark/gpu/matvec.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2378 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/models.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/models.ts`（20行・履歴2コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2378.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/models.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2378.1.1 [低][分析] `src/runtime/benchmark/gpu/models.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2378.1.2 [低][設計] `src/runtime/benchmark/gpu/models.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2378.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/models.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2378.2.1 [低][実装] `src/runtime/benchmark/gpu/models.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2378.2.2 [低][整合] `src/runtime/benchmark/gpu/models.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2378.3 [低][検証] `src/runtime/benchmark/gpu/models.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2378.3.1 [低][テスト] `src/runtime/benchmark/gpu/models.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2378.3.2 [低][CI] `src/runtime/benchmark/gpu/models.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2379 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/nan.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/nan.ts`（52行・履歴3コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2379.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/nan.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2379.1.1 [低][分析] `src/runtime/benchmark/gpu/nan.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2379.1.2 [低][設計] `src/runtime/benchmark/gpu/nan.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2379.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/nan.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2379.2.1 [低][実装] `src/runtime/benchmark/gpu/nan.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2379.2.2 [低][整合] `src/runtime/benchmark/gpu/nan.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2379.3 [低][検証] `src/runtime/benchmark/gpu/nan.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2379.3.1 [低][テスト] `src/runtime/benchmark/gpu/nan.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2379.3.2 [低][CI] `src/runtime/benchmark/gpu/nan.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2380 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/prompt.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/prompt.ts`（87行・履歴7コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2380.1 [低][ベンチマーク] `src/runtime/benchmark/gpu/prompt.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2380.1.1 [低][分析] `src/runtime/benchmark/gpu/prompt.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2380.1.2 [低][設計] `src/runtime/benchmark/gpu/prompt.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2380.2 [低][ベンチマーク] `src/runtime/benchmark/gpu/prompt.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2380.2.1 [低][実装] `src/runtime/benchmark/gpu/prompt.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2380.2.2 [低][整合] `src/runtime/benchmark/gpu/prompt.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2380.3 [低][検証] `src/runtime/benchmark/gpu/prompt.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2380.3.1 [低][テスト] `src/runtime/benchmark/gpu/prompt.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2380.3.2 [低][CI] `src/runtime/benchmark/gpu/prompt.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2382 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu.ts`（133行・履歴12コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2382.1 [低][ベンチマーク] `src/runtime/benchmark/gpu.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2382.1.1 [低][分析] `src/runtime/benchmark/gpu.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2382.1.2 [低][設計] `src/runtime/benchmark/gpu.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2382.2 [低][ベンチマーク] `src/runtime/benchmark/gpu.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2382.2.1 [低][実装] `src/runtime/benchmark/gpu.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2382.2.2 [低][整合] `src/runtime/benchmark/gpu.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2382.3 [低][検証] `src/runtime/benchmark/gpu.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2382.3.1 [低][テスト] `src/runtime/benchmark/gpu.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2382.3.2 [低][CI] `src/runtime/benchmark/gpu.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2383 [低][ベンチマーク][保守] `src/runtime/benchmark/madeup.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/madeup.ts`（33行・履歴12コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2383.1 [低][ベンチマーク] `src/runtime/benchmark/madeup.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2383.1.1 [低][分析] `src/runtime/benchmark/madeup.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2383.1.2 [低][設計] `src/runtime/benchmark/madeup.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2383.2 [低][ベンチマーク] `src/runtime/benchmark/madeup.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2383.2.1 [低][実装] `src/runtime/benchmark/madeup.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2383.2.2 [低][整合] `src/runtime/benchmark/madeup.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2383.3 [低][検証] `src/runtime/benchmark/madeup.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2383.3.1 [低][テスト] `src/runtime/benchmark/madeup.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2383.3.2 [低][CI] `src/runtime/benchmark/madeup.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2384 [低][ベンチマーク][保守] `src/runtime/benchmark/memory.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/memory.ts`（61行・履歴7コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2384.1 [低][ベンチマーク] `src/runtime/benchmark/memory.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2384.1.1 [低][分析] `src/runtime/benchmark/memory.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2384.1.2 [低][設計] `src/runtime/benchmark/memory.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2384.2 [低][ベンチマーク] `src/runtime/benchmark/memory.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2384.2.1 [低][実装] `src/runtime/benchmark/memory.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2384.2.2 [低][整合] `src/runtime/benchmark/memory.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2384.3 [低][検証] `src/runtime/benchmark/memory.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2384.3.1 [低][テスト] `src/runtime/benchmark/memory.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2384.3.2 [低][CI] `src/runtime/benchmark/memory.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2386 [低][ベンチマーク][保守] `src/runtime/benchmark/reader.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/reader.ts`（26行・履歴4コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2386.1 [低][ベンチマーク] `src/runtime/benchmark/reader.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2386.1.1 [低][分析] `src/runtime/benchmark/reader.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2386.1.2 [低][設計] `src/runtime/benchmark/reader.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2386.2 [低][ベンチマーク] `src/runtime/benchmark/reader.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2386.2.1 [低][実装] `src/runtime/benchmark/reader.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2386.2.2 [低][整合] `src/runtime/benchmark/reader.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2386.3 [低][検証] `src/runtime/benchmark/reader.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2386.3.1 [低][テスト] `src/runtime/benchmark/reader.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2386.3.2 [低][CI] `src/runtime/benchmark/reader.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2388 [低][ベンチマーク][保守] `src/runtime/benchmark/storage.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/storage.ts`（179行・履歴8コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2388.1 [低][ベンチマーク] `src/runtime/benchmark/storage.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2388.1.1 [低][分析] `src/runtime/benchmark/storage.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2388.1.2 [低][設計] `src/runtime/benchmark/storage.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2388.2 [低][ベンチマーク] `src/runtime/benchmark/storage.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2388.2.1 [低][実装] `src/runtime/benchmark/storage.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2388.2.2 [低][整合] `src/runtime/benchmark/storage.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2388.3 [低][検証] `src/runtime/benchmark/storage.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2388.3.1 [低][テスト] `src/runtime/benchmark/storage.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2388.3.2 [低][CI] `src/runtime/benchmark/storage.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2389 [低][ベンチマーク][保守] `src/runtime/benchmark/waiter.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/waiter.ts`（15行・履歴4コミット）の計測再現性と低 RAM 端末完走性を保証する。

#### T2389.1 [低][ベンチマーク] `src/runtime/benchmark/waiter.ts` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2389.1.1 [低][分析] `src/runtime/benchmark/waiter.ts` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2389.1.2 [低][設計] `src/runtime/benchmark/waiter.ts` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2389.2 [低][ベンチマーク] `src/runtime/benchmark/waiter.ts` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2389.2.1 [低][実装] `src/runtime/benchmark/waiter.ts` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2389.2.2 [低][整合] `src/runtime/benchmark/waiter.ts` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2389.3 [低][検証] `src/runtime/benchmark/waiter.ts` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2389.3.1 [低][テスト] `src/runtime/benchmark/waiter.ts` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2389.3.2 [低][CI] `src/runtime/benchmark/waiter.ts` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有用 Markdown 表ワンクリックコピー機能追加 — 状態: **未着手**
- 背景: Issue や `docs/notes/benchmarks/` への記録作業を短縮する。

#### T2395.1 [低][UI] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2395.1.1 [低][モバイル] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2395.1.2 [低][a11y] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2395.2 [低][UI] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2395.2.1 [低][実装] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2395.2.2 [低][i18n] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2395.3 [低][検証] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2395.3.1 [低][テスト] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2395.3.2 [低][ブラウザ] 「### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / int8 / int6 / Q6_K / Q4_K / ternary / binary）の 1.5B〜3B 帯速度・メモリ・品質 3 軸比較更新 — 状態: **未着手**
- 背景: 推奨量子化ポリシーの根拠を最新化する。

#### T2396.1 [低][ベンチマーク] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2396.1.1 [低][分析] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2396.1.2 [低][設計] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2396.2 [低][ベンチマーク] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2396.2.1 [低][実装] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2396.2.2 [低][整合] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2396.3 [低][検証] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2396.3.1 [低][テスト] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2396.3.2 [低][CI] 「### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / i…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳（HTML / JS / Pyodide / WASM / Model / Shader compile）のウォーターフォール計測追加 — 状態: **未着手**
- 背景: 体感待ち時間の最大要因を継続特定する。

#### T2397.1 [低][ベンチマーク] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2397.1.1 [低][分析] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2397.1.2 [低][設計] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2397.2 [低][ベンチマーク] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2397.2.1 [低][実装] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2397.2.2 [低][整合] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2397.3 [低][検証] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2397.3.1 [低][テスト] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2397.3.2 [低][CI] 「### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャンク結合速度・キャッシュヒット時起動速度の継続ベンチ項目追加 — 状態: **未着手**
- 背景: ストレージ起因の遅延を可視化する。

#### T2398.1 [低][ベンチマーク] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2398.1.1 [低][分析] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2398.1.2 [低][設計] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2398.2 [低][ベンチマーク] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2398.2.1 [低][実装] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2398.2.2 [低][整合] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2398.3 [低][検証] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2398.3.1 [低][テスト] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2398.3.2 [低][CI] 「### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像エンコード + LLM プリフィル + デコード）のエンドツーエンドレイテンシ計測追加 — 状態: **未着手**
- 背景: 画像質問の体感速度を定量管理する。

#### T2399.1 [低][ベンチマーク] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2399.1.1 [低][分析] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2399.1.2 [低][設計] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2399.2 [低][ベンチマーク] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2399.2.1 [低][実装] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2399.2.2 [低][整合] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2399.3 [低][検証] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2399.3.1 [低][テスト] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2399.3.2 [低][CI] 「### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め込み + ハイブリッド検索 + 生成）のエンドツーエンドレイテンシ計測追加 — 状態: **未着手**
- 背景: ドキュメント質問のボトルネックを可視化する。

#### T2400.1 [低][ベンチマーク] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2400.1.1 [低][分析] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2400.1.2 [低][設計] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2400.2 [低][ベンチマーク] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2400.2.1 [低][実装] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2400.2.2 [低][整合] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2400.3 [低][検証] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2400.3.1 [低][テスト] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2400.3.2 [低][CI] 「### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2401 [低][カタログ][検証] カタログモデル `tiny-lm`（SB Intuitions tiny-lm 29M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `tiny-lm` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2401.1 [低][カタログ] `tiny-lm` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2401.1.1 [低][検証] `tiny-lm` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2401.1.2 [低][ライセンス] `tiny-lm` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2401.2 [低][カタログ] `tiny-lm` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2401.2.1 [低][Python] `tiny-lm` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2401.2.2 [低][UI] `tiny-lm` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2401.3 [低][検証] `tiny-lm` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2401.3.1 [低][テスト] `tiny-lm` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2401.3.2 [低][CI] `tiny-lm` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2402 [低][カタログ][検証] カタログモデル `firefox-en-ja`（Mozilla Firefox Translations English → Japanese）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `firefox-en-ja` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2402.1 [低][カタログ] `firefox-en-ja` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2402.1.1 [低][検証] `firefox-en-ja` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2402.1.2 [低][ライセンス] `firefox-en-ja` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2402.2 [低][カタログ] `firefox-en-ja` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2402.2.1 [低][Python] `firefox-en-ja` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2402.2.2 [低][UI] `firefox-en-ja` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2402.3 [低][検証] `firefox-en-ja` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2402.3.1 [低][テスト] `firefox-en-ja` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2402.3.2 [低][CI] `firefox-en-ja` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2403 [低][カタログ][検証] カタログモデル `firefox-ja-en-android`（Mozilla Firefox Translations Japanese → English (Android)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `firefox-ja-en-android` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2403.1 [低][カタログ] `firefox-ja-en-android` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2403.1.1 [低][検証] `firefox-ja-en-android` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2403.1.2 [低][ライセンス] `firefox-ja-en-android` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2403.2 [低][カタログ] `firefox-ja-en-android` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2403.2.1 [低][Python] `firefox-ja-en-android` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2403.2.2 [低][UI] `firefox-ja-en-android` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2403.3 [低][検証] `firefox-ja-en-android` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2403.3.1 [低][テスト] `firefox-ja-en-android` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2403.3.2 [低][CI] `firefox-ja-en-android` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2404 [低][カタログ][検証] カタログモデル `firefox-ja-en`（Mozilla Firefox Translations Japanese → English (desktop)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `firefox-ja-en` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2404.1 [低][カタログ] `firefox-ja-en` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2404.1.1 [低][検証] `firefox-ja-en` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2404.1.2 [低][ライセンス] `firefox-ja-en` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2404.2 [低][カタログ] `firefox-ja-en` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2404.2.1 [低][Python] `firefox-ja-en` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2404.2.2 [低][UI] `firefox-ja-en` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2404.3 [低][検証] `firefox-ja-en` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2404.3.1 [低][テスト] `firefox-ja-en` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2404.3.2 [低][CI] `firefox-ja-en` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2405 [低][カタログ][検証] カタログモデル `llm-jp-3-150m`（llm-jp-3 150M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `llm-jp-3-150m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2405.1 [低][カタログ] `llm-jp-3-150m` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2405.1.1 [低][検証] `llm-jp-3-150m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2405.1.2 [低][ライセンス] `llm-jp-3-150m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2405.2 [低][カタログ] `llm-jp-3-150m` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2405.2.1 [低][Python] `llm-jp-3-150m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2405.2.2 [低][UI] `llm-jp-3-150m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2405.3 [低][検証] `llm-jp-3-150m` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2405.3.1 [低][テスト] `llm-jp-3-150m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2405.3.2 [低][CI] `llm-jp-3-150m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2406 [低][カタログ][検証] カタログモデル `stories260K`（Andrej Karpathy TinyStories 260K）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories260K` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2406.1 [低][カタログ] `stories260K` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2406.1.1 [低][検証] `stories260K` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2406.1.2 [低][ライセンス] `stories260K` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2406.2 [低][カタログ] `stories260K` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2406.2.1 [低][Python] `stories260K` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2406.2.2 [低][UI] `stories260K` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2406.3 [低][検証] `stories260K` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2406.3.1 [低][テスト] `stories260K` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2406.3.2 [低][CI] `stories260K` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2407 [低][カタログ][検証] カタログモデル `stories3_5M`（Ellis Hoag TinyStories 3.5M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories3_5M` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2407.1 [低][カタログ] `stories3_5M` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2407.1.1 [低][検証] `stories3_5M` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2407.1.2 [低][ライセンス] `stories3_5M` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2407.2 [低][カタログ] `stories3_5M` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2407.2.1 [低][Python] `stories3_5M` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2407.2.2 [低][UI] `stories3_5M` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2407.3 [低][検証] `stories3_5M` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2407.3.1 [低][テスト] `stories3_5M` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2407.3.2 [低][CI] `stories3_5M` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2408 [低][カタログ][検証] カタログモデル `stories15M`（Andrej Karpathy TinyStories 15M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories15M` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2408.1 [低][カタログ] `stories15M` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2408.1.1 [低][検証] `stories15M` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2408.1.2 [低][ライセンス] `stories15M` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2408.2 [低][カタログ] `stories15M` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2408.2.1 [低][Python] `stories15M` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2408.2.2 [低][UI] `stories15M` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2408.3 [低][検証] `stories15M` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2408.3.1 [低][テスト] `stories15M` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2408.3.2 [低][CI] `stories15M` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2409 [低][カタログ][検証] カタログモデル `stories42M`（Andrej Karpathy TinyStories 42M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories42M` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2409.1 [低][カタログ] `stories42M` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2409.1.1 [低][検証] `stories42M` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2409.1.2 [低][ライセンス] `stories42M` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2409.2 [低][カタログ] `stories42M` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2409.2.1 [低][Python] `stories42M` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2409.2.2 [低][UI] `stories42M` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2409.3 [低][検証] `stories42M` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2409.3.1 [低][テスト] `stories42M` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2409.3.2 [低][CI] `stories42M` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2410 [低][カタログ][検証] カタログモデル `tiny-lm-f16`（SB Intuitions tiny-lm 29M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `tiny-lm-f16` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2410.1 [低][カタログ] `tiny-lm-f16` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2410.1.1 [低][検証] `tiny-lm-f16` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2410.1.2 [低][ライセンス] `tiny-lm-f16` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2410.2 [低][カタログ] `tiny-lm-f16` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2410.2.1 [低][Python] `tiny-lm-f16` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2410.2.2 [低][UI] `tiny-lm-f16` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2410.3 [低][検証] `tiny-lm-f16` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2410.3.1 [低][テスト] `tiny-lm-f16` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2410.3.2 [低][CI] `tiny-lm-f16` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2411 [低][カタログ][検証] カタログモデル `llm-jp-3-150m-f16`（llm-jp-3 150M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `llm-jp-3-150m-f16` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2411.1 [低][カタログ] `llm-jp-3-150m-f16` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2411.1.1 [低][検証] `llm-jp-3-150m-f16` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2411.1.2 [低][ライセンス] `llm-jp-3-150m-f16` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2411.2 [低][カタログ] `llm-jp-3-150m-f16` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2411.2.1 [低][Python] `llm-jp-3-150m-f16` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2411.2.2 [低][UI] `llm-jp-3-150m-f16` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2411.3 [低][検証] `llm-jp-3-150m-f16` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2411.3.1 [低][テスト] `llm-jp-3-150m-f16` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2411.3.2 [低][CI] `llm-jp-3-150m-f16` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2412 [低][カタログ][検証] カタログモデル `stories15M-f32`（Andrej Karpathy TinyStories 15M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories15M-f32` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2412.1 [低][カタログ] `stories15M-f32` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2412.1.1 [低][検証] `stories15M-f32` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2412.1.2 [低][ライセンス] `stories15M-f32` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2412.2 [低][カタログ] `stories15M-f32` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2412.2.1 [低][Python] `stories15M-f32` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2412.2.2 [低][UI] `stories15M-f32` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2412.3 [低][検証] `stories15M-f32` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2412.3.1 [低][テスト] `stories15M-f32` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2412.3.2 [低][CI] `stories15M-f32` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2413 [低][カタログ][検証] カタログモデル `stories42M-f32`（Andrej Karpathy TinyStories 42M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories42M-f32` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2413.1 [低][カタログ] `stories42M-f32` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2413.1.1 [低][検証] `stories42M-f32` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2413.1.2 [低][ライセンス] `stories42M-f32` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2413.2 [低][カタログ] `stories42M-f32` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2413.2.1 [低][Python] `stories42M-f32` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2413.2.2 [低][UI] `stories42M-f32` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2413.3 [低][検証] `stories42M-f32` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2413.3.1 [低][テスト] `stories42M-f32` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2413.3.2 [低][CI] `stories42M-f32` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2414 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-xsmall`（rinna japanese-gpt2 xsmall）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt2-xsmall` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2414.1 [低][カタログ] `hf-japanese-gpt2-xsmall` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2414.1.1 [低][検証] `hf-japanese-gpt2-xsmall` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2414.1.2 [低][ライセンス] `hf-japanese-gpt2-xsmall` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2414.2 [低][カタログ] `hf-japanese-gpt2-xsmall` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2414.2.1 [低][Python] `hf-japanese-gpt2-xsmall` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2414.2.2 [低][UI] `hf-japanese-gpt2-xsmall` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2414.3 [低][検証] `hf-japanese-gpt2-xsmall` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2414.3.1 [低][テスト] `hf-japanese-gpt2-xsmall` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2414.3.2 [低][CI] `hf-japanese-gpt2-xsmall` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2415 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-small`（rinna japanese-gpt2 small）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt2-small` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2415.1 [低][カタログ] `hf-japanese-gpt2-small` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2415.1.1 [低][検証] `hf-japanese-gpt2-small` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2415.1.2 [低][ライセンス] `hf-japanese-gpt2-small` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2415.2 [低][カタログ] `hf-japanese-gpt2-small` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2415.2.1 [低][Python] `hf-japanese-gpt2-small` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2415.2.2 [低][UI] `hf-japanese-gpt2-small` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2415.3 [低][検証] `hf-japanese-gpt2-small` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2415.3.1 [低][テスト] `hf-japanese-gpt2-small` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2415.3.2 [低][CI] `hf-japanese-gpt2-small` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2416 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-150m-instruct3`（llm-jp-3 150M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-150m-instruct3` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2416.1 [低][カタログ] `hf-llm-jp-3-150m-instruct3` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2416.1.1 [低][検証] `hf-llm-jp-3-150m-instruct3` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2416.1.2 [低][ライセンス] `hf-llm-jp-3-150m-instruct3` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2416.2 [低][カタログ] `hf-llm-jp-3-150m-instruct3` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2416.2.1 [低][Python] `hf-llm-jp-3-150m-instruct3` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2416.2.2 [低][UI] `hf-llm-jp-3-150m-instruct3` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2416.3 [低][検証] `hf-llm-jp-3-150m-instruct3` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2416.3.1 [低][テスト] `hf-llm-jp-3-150m-instruct3` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2416.3.2 [低][CI] `hf-llm-jp-3-150m-instruct3` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2417 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-neox-small`（rinna japanese-gpt-neox small）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt-neox-small` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2417.1 [低][カタログ] `hf-japanese-gpt-neox-small` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2417.1.1 [低][検証] `hf-japanese-gpt-neox-small` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2417.1.2 [低][ライセンス] `hf-japanese-gpt-neox-small` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2417.2 [低][カタログ] `hf-japanese-gpt-neox-small` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2417.2.1 [低][Python] `hf-japanese-gpt-neox-small` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2417.2.2 [低][UI] `hf-japanese-gpt-neox-small` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2417.3 [低][検証] `hf-japanese-gpt-neox-small` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2417.3.1 [低][テスト] `hf-japanese-gpt-neox-small` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2417.3.2 [低][CI] `hf-japanese-gpt-neox-small` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2418 [低][カタログ][検証] カタログモデル `hf-lfm2.5-230m`（Liquid AI LFM2.5 230M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2.5-230m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2418.1 [低][カタログ] `hf-lfm2.5-230m` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2418.1.1 [低][検証] `hf-lfm2.5-230m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2418.1.2 [低][ライセンス] `hf-lfm2.5-230m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2418.2 [低][カタログ] `hf-lfm2.5-230m` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2418.2.1 [低][Python] `hf-lfm2.5-230m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2418.2.2 [低][UI] `hf-lfm2.5-230m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2418.3 [低][検証] `hf-lfm2.5-230m` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2418.3.1 [低][テスト] `hf-lfm2.5-230m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2418.3.2 [低][CI] `hf-lfm2.5-230m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2419 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1c-lfm2-350m-q4`（Shisa V2.1c LFM2 350M (4-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-shisa-v2.1c-lfm2-350m-q4` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2419.1 [低][カタログ] `hf-shisa-v2.1c-lfm2-350m-q4` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2419.1.1 [低][検証] `hf-shisa-v2.1c-lfm2-350m-q4` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2419.1.2 [低][ライセンス] `hf-shisa-v2.1c-lfm2-350m-q4` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2419.2 [低][カタログ] `hf-shisa-v2.1c-lfm2-350m-q4` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2419.2.1 [低][Python] `hf-shisa-v2.1c-lfm2-350m-q4` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2419.2.2 [低][UI] `hf-shisa-v2.1c-lfm2-350m-q4` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2419.3 [低][検証] `hf-shisa-v2.1c-lfm2-350m-q4` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2419.3.1 [低][テスト] `hf-shisa-v2.1c-lfm2-350m-q4` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2419.3.2 [低][CI] `hf-shisa-v2.1c-lfm2-350m-q4` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2420 [低][カタログ][検証] カタログモデル `hf-gemma-3-270m`（Google Gemma 3 270M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-3-270m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2420.1 [低][カタログ] `hf-gemma-3-270m` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2420.1.1 [低][検証] `hf-gemma-3-270m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2420.1.2 [低][ライセンス] `hf-gemma-3-270m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2420.2 [低][カタログ] `hf-gemma-3-270m` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2420.2.1 [低][Python] `hf-gemma-3-270m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2420.2.2 [低][UI] `hf-gemma-3-270m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2420.3 [低][検証] `hf-gemma-3-270m` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2420.3.1 [低][テスト] `hf-gemma-3-270m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2420.3.2 [低][CI] `hf-gemma-3-270m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2421 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-medium`（rinna japanese-gpt2 medium）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt2-medium` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2421.1 [低][カタログ] `hf-japanese-gpt2-medium` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2421.1.1 [低][検証] `hf-japanese-gpt2-medium` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2421.1.2 [低][ライセンス] `hf-japanese-gpt2-medium` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2421.2 [低][カタログ] `hf-japanese-gpt2-medium` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2421.2.1 [低][Python] `hf-japanese-gpt2-medium` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2421.2.2 [低][UI] `hf-japanese-gpt2-medium` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2421.3 [低][検証] `hf-japanese-gpt2-medium` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2421.3.1 [低][テスト] `hf-japanese-gpt2-medium` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2421.3.2 [低][CI] `hf-japanese-gpt2-medium` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2422 [低][カタログ][検証] カタログモデル `hf-lfm2.5-350m`（Liquid AI LFM2.5 350M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2.5-350m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2422.1 [低][カタログ] `hf-lfm2.5-350m` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2422.1.1 [低][検証] `hf-lfm2.5-350m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2422.1.2 [低][ライセンス] `hf-lfm2.5-350m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2422.2 [低][カタログ] `hf-lfm2.5-350m` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2422.2.1 [低][Python] `hf-lfm2.5-350m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2422.2.2 [低][UI] `hf-lfm2.5-350m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2422.3 [低][検証] `hf-lfm2.5-350m` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2422.3.1 [低][テスト] `hf-lfm2.5-350m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2422.3.2 [低][CI] `hf-lfm2.5-350m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2423 [低][カタログ][検証] カタログモデル `hf-lfm2-350m-enjp-mt-to-japanese`（Liquid AI LFM2 350M ENJP-MT (English → Japanese)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2-350m-enjp-mt-to-japanese` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2423.1 [低][カタログ] `hf-lfm2-350m-enjp-mt-to-japanese` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2423.1.1 [低][検証] `hf-lfm2-350m-enjp-mt-to-japanese` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2423.1.2 [低][ライセンス] `hf-lfm2-350m-enjp-mt-to-japanese` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2423.2 [低][カタログ] `hf-lfm2-350m-enjp-mt-to-japanese` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2423.2.1 [低][Python] `hf-lfm2-350m-enjp-mt-to-japanese` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2423.2.2 [低][UI] `hf-lfm2-350m-enjp-mt-to-japanese` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2423.3 [低][検証] `hf-lfm2-350m-enjp-mt-to-japanese` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2423.3.1 [低][テスト] `hf-lfm2-350m-enjp-mt-to-japanese` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2423.3.2 [低][CI] `hf-lfm2-350m-enjp-mt-to-japanese` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2424 [低][カタログ][検証] カタログモデル `hf-lfm2-350m-enjp-mt-to-english`（Liquid AI LFM2 350M ENJP-MT (Japanese → English)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2-350m-enjp-mt-to-english` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2424.1 [低][カタログ] `hf-lfm2-350m-enjp-mt-to-english` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2424.1.1 [低][検証] `hf-lfm2-350m-enjp-mt-to-english` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2424.1.2 [低][ライセンス] `hf-lfm2-350m-enjp-mt-to-english` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2424.2 [低][カタログ] `hf-lfm2-350m-enjp-mt-to-english` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2424.2.1 [低][Python] `hf-lfm2-350m-enjp-mt-to-english` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2424.2.2 [低][UI] `hf-lfm2-350m-enjp-mt-to-english` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2424.3 [低][検証] `hf-lfm2-350m-enjp-mt-to-english` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2424.3.1 [低][テスト] `hf-lfm2-350m-enjp-mt-to-english` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2424.3.2 [低][CI] `hf-lfm2-350m-enjp-mt-to-english` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2425 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1c-lfm2-350m`（Shisa V2.1c LFM2 350M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-shisa-v2.1c-lfm2-350m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2425.1 [低][カタログ] `hf-shisa-v2.1c-lfm2-350m` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2425.1.1 [低][検証] `hf-shisa-v2.1c-lfm2-350m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2425.1.2 [低][ライセンス] `hf-shisa-v2.1c-lfm2-350m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2425.2 [低][カタログ] `hf-shisa-v2.1c-lfm2-350m` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2425.2.1 [低][Python] `hf-shisa-v2.1c-lfm2-350m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2425.2.2 [低][UI] `hf-shisa-v2.1c-lfm2-350m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2425.3 [低][検証] `hf-shisa-v2.1c-lfm2-350m` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2425.3.1 [低][テスト] `hf-shisa-v2.1c-lfm2-350m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2425.3.2 [低][CI] `hf-shisa-v2.1c-lfm2-350m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2426 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-1.7b`（Prism ML Ternary Bonsai 1.7B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ternary-bonsai-1.7b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2426.1 [低][カタログ] `hf-ternary-bonsai-1.7b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2426.1.1 [低][検証] `hf-ternary-bonsai-1.7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2426.1.2 [低][ライセンス] `hf-ternary-bonsai-1.7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2426.2 [低][カタログ] `hf-ternary-bonsai-1.7b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2426.2.1 [低][Python] `hf-ternary-bonsai-1.7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2426.2.2 [低][UI] `hf-ternary-bonsai-1.7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2426.3 [低][検証] `hf-ternary-bonsai-1.7b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2426.3.1 [低][テスト] `hf-ternary-bonsai-1.7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2426.3.2 [低][CI] `hf-ternary-bonsai-1.7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2427 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-440m`（llm-jp-3 440M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-440m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2427.1 [低][カタログ] `hf-llm-jp-3-440m` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2427.1.1 [低][検証] `hf-llm-jp-3-440m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2427.1.2 [低][ライセンス] `hf-llm-jp-3-440m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2427.2 [低][カタログ] `hf-llm-jp-3-440m` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2427.2.1 [低][Python] `hf-llm-jp-3-440m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2427.2.2 [低][UI] `hf-llm-jp-3-440m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2427.3 [低][検証] `hf-llm-jp-3-440m` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2427.3.1 [低][テスト] `hf-llm-jp-3-440m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2427.3.2 [低][CI] `hf-llm-jp-3-440m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2428 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-440m-instruct3`（llm-jp-3 440M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-440m-instruct3` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2428.1 [低][カタログ] `hf-llm-jp-3-440m-instruct3` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2428.1.1 [低][検証] `hf-llm-jp-3-440m-instruct3` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2428.1.2 [低][ライセンス] `hf-llm-jp-3-440m-instruct3` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2428.2 [低][カタログ] `hf-llm-jp-3-440m-instruct3` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2428.2.1 [低][Python] `hf-llm-jp-3-440m-instruct3` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2428.2.2 [低][UI] `hf-llm-jp-3-440m-instruct3` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2428.3 [低][検証] `hf-llm-jp-3-440m-instruct3` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2428.3.1 [低][テスト] `hf-llm-jp-3-440m-instruct3` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2428.3.2 [低][CI] `hf-llm-jp-3-440m-instruct3` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2429 [低][カタログ][検証] カタログモデル `hf-qwen2.5-0.5b-instruct`（Alibaba Qwen2.5 0.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen2.5-0.5b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2429.1 [低][カタログ] `hf-qwen2.5-0.5b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2429.1.1 [低][検証] `hf-qwen2.5-0.5b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2429.1.2 [低][ライセンス] `hf-qwen2.5-0.5b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2429.2 [低][カタログ] `hf-qwen2.5-0.5b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2429.2.1 [低][Python] `hf-qwen2.5-0.5b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2429.2.2 [低][UI] `hf-qwen2.5-0.5b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2429.3 [低][検証] `hf-qwen2.5-0.5b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2429.3.1 [低][テスト] `hf-qwen2.5-0.5b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2429.3.2 [低][CI] `hf-qwen2.5-0.5b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2430 [低][カタログ][検証] カタログモデル `hf-bonsai-4b`（Prism ML Bonsai 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-bonsai-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2430.1 [低][カタログ] `hf-bonsai-4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2430.1.1 [低][検証] `hf-bonsai-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2430.1.2 [低][ライセンス] `hf-bonsai-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2430.2 [低][カタログ] `hf-bonsai-4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2430.2.1 [低][Python] `hf-bonsai-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2430.2.2 [低][UI] `hf-bonsai-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2430.3 [低][検証] `hf-bonsai-4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2430.3.1 [低][テスト] `hf-bonsai-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2430.3.2 [低][CI] `hf-bonsai-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2431 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-0.8b-q2`（PFN PLaMo 3 Translate 0.8B (2-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-translate-0.8b-q2` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2431.1 [低][カタログ] `hf-plamo-3-translate-0.8b-q2` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2431.1.1 [低][検証] `hf-plamo-3-translate-0.8b-q2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2431.1.2 [低][ライセンス] `hf-plamo-3-translate-0.8b-q2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2431.2 [低][カタログ] `hf-plamo-3-translate-0.8b-q2` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2431.2.1 [低][Python] `hf-plamo-3-translate-0.8b-q2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2431.2.2 [低][UI] `hf-plamo-3-translate-0.8b-q2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2431.3 [低][検証] `hf-plamo-3-translate-0.8b-q2` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2431.3.1 [低][テスト] `hf-plamo-3-translate-0.8b-q2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2431.3.2 [低][CI] `hf-plamo-3-translate-0.8b-q2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2432 [低][カタログ][検証] カタログモデル `hf-qwen3-0.6b-thinking`（Alibaba Qwen3 0.6B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-0.6b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2432.1 [低][カタログ] `hf-qwen3-0.6b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2432.1.1 [低][検証] `hf-qwen3-0.6b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2432.1.2 [低][ライセンス] `hf-qwen3-0.6b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2432.2 [低][カタログ] `hf-qwen3-0.6b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2432.2.1 [低][Python] `hf-qwen3-0.6b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2432.2.2 [低][UI] `hf-qwen3-0.6b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2432.3 [低][検証] `hf-qwen3-0.6b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2432.3.1 [低][テスト] `hf-qwen3-0.6b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2432.3.2 [低][CI] `hf-qwen3-0.6b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2433 [低][カタログ][検証] カタログモデル `hf-qwen3-0.6b`（Alibaba Qwen3 0.6B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-0.6b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2433.1 [低][カタログ] `hf-qwen3-0.6b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2433.1.1 [低][検証] `hf-qwen3-0.6b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2433.1.2 [低][ライセンス] `hf-qwen3-0.6b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2433.2 [低][カタログ] `hf-qwen3-0.6b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2433.2.1 [低][Python] `hf-qwen3-0.6b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2433.2.2 [低][UI] `hf-qwen3-0.6b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2433.3 [低][検証] `hf-qwen3-0.6b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2433.3.1 [低][テスト] `hf-qwen3-0.6b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2433.3.2 [低][CI] `hf-qwen3-0.6b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2434 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-0.8b`（PFN PLaMo 3 Translate 0.8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-translate-0.8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2434.1 [低][カタログ] `hf-plamo-3-translate-0.8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2434.1.1 [低][検証] `hf-plamo-3-translate-0.8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2434.1.2 [低][ライセンス] `hf-plamo-3-translate-0.8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2434.2 [低][カタログ] `hf-plamo-3-translate-0.8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2434.2.1 [低][Python] `hf-plamo-3-translate-0.8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2434.2.2 [低][UI] `hf-plamo-3-translate-0.8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2434.3 [低][検証] `hf-plamo-3-translate-0.8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2434.3.1 [低][テスト] `hf-plamo-3-translate-0.8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2434.3.2 [低][CI] `hf-plamo-3-translate-0.8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2435 [低][カタログ][検証] カタログモデル `hf-lfm2-700m`（Liquid AI LFM2 700M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2-700m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2435.1 [低][カタログ] `hf-lfm2-700m` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2435.1.1 [低][検証] `hf-lfm2-700m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2435.1.2 [低][ライセンス] `hf-lfm2-700m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2435.2 [低][カタログ] `hf-lfm2-700m` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2435.2.1 [低][Python] `hf-lfm2-700m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2435.2.2 [低][UI] `hf-lfm2-700m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2435.3 [低][検証] `hf-lfm2-700m` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2435.3.1 [低][テスト] `hf-lfm2-700m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2435.3.2 [低][CI] `hf-lfm2-700m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2436 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-thinking`（Alibaba Qwen3.5 0.8B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-0.8b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2436.1 [低][カタログ] `hf-qwen3.5-0.8b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2436.1.1 [低][検証] `hf-qwen3.5-0.8b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2436.1.2 [低][ライセンス] `hf-qwen3.5-0.8b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2436.2 [低][カタログ] `hf-qwen3.5-0.8b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2436.2.1 [低][Python] `hf-qwen3.5-0.8b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2436.2.2 [低][UI] `hf-qwen3.5-0.8b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2436.3 [低][検証] `hf-qwen3.5-0.8b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2436.3.1 [低][テスト] `hf-qwen3.5-0.8b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2436.3.2 [低][CI] `hf-qwen3.5-0.8b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2437 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b`（Alibaba Qwen3.5 0.8B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-0.8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2437.1 [低][カタログ] `hf-qwen3.5-0.8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2437.1.1 [低][検証] `hf-qwen3.5-0.8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2437.1.2 [低][ライセンス] `hf-qwen3.5-0.8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2437.2 [低][カタログ] `hf-qwen3.5-0.8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2437.2.1 [低][Python] `hf-qwen3.5-0.8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2437.2.2 [低][UI] `hf-qwen3.5-0.8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2437.3 [低][検証] `hf-qwen3.5-0.8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2437.3.1 [低][テスト] `hf-qwen3.5-0.8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2437.3.2 [低][CI] `hf-qwen3.5-0.8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2438 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking`（Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2438.1 [低][カタログ] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2438.1.1 [低][検証] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2438.1.2 [低][ライセンス] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2438.2 [低][カタログ] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2438.2.1 [低][Python] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2438.2.2 [低][UI] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2438.3 [低][検証] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2438.3.1 [低][テスト] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2438.3.2 [低][CI] `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2439 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-japanese-sft-v2.5`（Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-0.8b-japanese-sft-v2.5` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2439.1 [低][カタログ] `hf-qwen3.5-0.8b-japanese-sft-v2.5` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2439.1.1 [低][検証] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2439.1.2 [低][ライセンス] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2439.2 [低][カタログ] `hf-qwen3.5-0.8b-japanese-sft-v2.5` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2439.2.1 [低][Python] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2439.2.2 [低][UI] `hf-qwen3.5-0.8b-japanese-sft-v2.5` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2439.3 [低][検証] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2439.3.1 [低][テスト] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2439.3.2 [低][CI] `hf-qwen3.5-0.8b-japanese-sft-v2.5` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2440 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-0.5b`（SB Intuitions sarashina2.2 0.5B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-0.5b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2440.1 [低][カタログ] `hf-sarashina2.2-0.5b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2440.1.1 [低][検証] `hf-sarashina2.2-0.5b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2440.1.2 [低][ライセンス] `hf-sarashina2.2-0.5b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2440.2 [低][カタログ] `hf-sarashina2.2-0.5b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2440.2.1 [低][Python] `hf-sarashina2.2-0.5b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2440.2.2 [低][UI] `hf-sarashina2.2-0.5b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2440.3 [低][検証] `hf-sarashina2.2-0.5b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2440.3.1 [低][テスト] `hf-sarashina2.2-0.5b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2440.3.2 [低][CI] `hf-sarashina2.2-0.5b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2441 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-0.5b-instruct`（SB Intuitions sarashina2.2 0.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-0.5b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2441.1 [低][カタログ] `hf-sarashina2.2-0.5b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2441.1.1 [低][検証] `hf-sarashina2.2-0.5b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2441.1.2 [低][ライセンス] `hf-sarashina2.2-0.5b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2441.2 [低][カタログ] `hf-sarashina2.2-0.5b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2441.2.1 [低][Python] `hf-sarashina2.2-0.5b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2441.2.2 [低][UI] `hf-sarashina2.2-0.5b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2441.3 [低][検証] `hf-sarashina2.2-0.5b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2441.3.1 [低][テスト] `hf-sarashina2.2-0.5b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2441.3.2 [低][CI] `hf-sarashina2.2-0.5b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2442 [低][カタログ][検証] カタログモデル `hf-cat-translate-0.8b`（CyberAgent CAT-Translate 0.8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-cat-translate-0.8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2442.1 [低][カタログ] `hf-cat-translate-0.8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2442.1.1 [低][検証] `hf-cat-translate-0.8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2442.1.2 [低][ライセンス] `hf-cat-translate-0.8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2442.2 [低][カタログ] `hf-cat-translate-0.8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2442.2.1 [低][Python] `hf-cat-translate-0.8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2442.2.2 [低][UI] `hf-cat-translate-0.8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2442.3 [低][検証] `hf-cat-translate-0.8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2442.3.1 [低][テスト] `hf-cat-translate-0.8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2442.3.2 [低][CI] `hf-cat-translate-0.8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2443 [低][カタログ][検証] カタログモデル `hf-plamo-3-610m-fin-instruct`（PFN PLaMo 3 610M Fin Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-610m-fin-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2443.1 [低][カタログ] `hf-plamo-3-610m-fin-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2443.1.1 [低][検証] `hf-plamo-3-610m-fin-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2443.1.2 [低][ライセンス] `hf-plamo-3-610m-fin-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2443.2 [低][カタログ] `hf-plamo-3-610m-fin-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2443.2.1 [低][Python] `hf-plamo-3-610m-fin-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2443.2.2 [低][UI] `hf-plamo-3-610m-fin-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2443.3 [低][検証] `hf-plamo-3-610m-fin-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2443.3.1 [低][テスト] `hf-plamo-3-610m-fin-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2443.3.2 [低][CI] `hf-plamo-3-610m-fin-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2444 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-980m-instruct3`（llm-jp-3 980M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-980m-instruct3` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2444.1 [低][カタログ] `hf-llm-jp-3-980m-instruct3` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2444.1.1 [低][検証] `hf-llm-jp-3-980m-instruct3` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2444.1.2 [低][ライセンス] `hf-llm-jp-3-980m-instruct3` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2444.2 [低][カタログ] `hf-llm-jp-3-980m-instruct3` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2444.2.1 [低][Python] `hf-llm-jp-3-980m-instruct3` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2444.2.2 [低][UI] `hf-llm-jp-3-980m-instruct3` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2444.3 [低][検証] `hf-llm-jp-3-980m-instruct3` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2444.3.1 [低][テスト] `hf-llm-jp-3-980m-instruct3` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2444.3.2 [低][CI] `hf-llm-jp-3-980m-instruct3` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2445 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-4b`（Prism ML Ternary Bonsai 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ternary-bonsai-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2445.1 [低][カタログ] `hf-ternary-bonsai-4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2445.1.1 [低][検証] `hf-ternary-bonsai-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2445.1.2 [低][ライセンス] `hf-ternary-bonsai-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2445.2 [低][カタログ] `hf-ternary-bonsai-4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2445.2.1 [低][Python] `hf-ternary-bonsai-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2445.2.2 [低][UI] `hf-ternary-bonsai-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2445.3 [低][検証] `hf-ternary-bonsai-4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2445.3.1 [低][テスト] `hf-ternary-bonsai-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2445.3.2 [低][CI] `hf-ternary-bonsai-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2446 [低][カタログ][検証] カタログモデル `hf-gemma-3-1b`（Google Gemma 3 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-3-1b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2446.1 [低][カタログ] `hf-gemma-3-1b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2446.1.1 [低][検証] `hf-gemma-3-1b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2446.1.2 [低][ライセンス] `hf-gemma-3-1b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2446.2 [低][カタログ] `hf-gemma-3-1b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2446.2.1 [低][Python] `hf-gemma-3-1b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2446.2.2 [低][UI] `hf-gemma-3-1b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2446.3 [低][検証] `hf-gemma-3-1b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2446.3.1 [低][テスト] `hf-gemma-3-1b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2446.3.2 [低][CI] `hf-gemma-3-1b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2447 [低][カタログ][検証] カタログモデル `hf-bonsai-8b`（Prism ML Bonsai 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-bonsai-8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2447.1 [低][カタログ] `hf-bonsai-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2447.1.1 [低][検証] `hf-bonsai-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2447.1.2 [低][ライセンス] `hf-bonsai-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2447.2 [低][カタログ] `hf-bonsai-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2447.2.1 [低][Python] `hf-bonsai-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2447.2.2 [低][UI] `hf-bonsai-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2447.3 [低][検証] `hf-bonsai-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2447.3.1 [低][テスト] `hf-bonsai-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2447.3.2 [低][CI] `hf-bonsai-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2448 [低][カタログ][検証] カタログモデル `hf-lfm2.5-1.2b-instruct`（Liquid AI LFM2.5 1.2B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2.5-1.2b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2448.1 [低][カタログ] `hf-lfm2.5-1.2b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2448.1.1 [低][検証] `hf-lfm2.5-1.2b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2448.1.2 [低][ライセンス] `hf-lfm2.5-1.2b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2448.2 [低][カタログ] `hf-lfm2.5-1.2b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2448.2.1 [低][Python] `hf-lfm2.5-1.2b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2448.2.2 [低][UI] `hf-lfm2.5-1.2b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2448.3 [低][検証] `hf-lfm2.5-1.2b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2448.3.1 [低][テスト] `hf-lfm2.5-1.2b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2448.3.2 [低][CI] `hf-lfm2.5-1.2b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2449 [低][カタログ][検証] カタログモデル `hf-lfm2.5-1.2b-jp`（Liquid AI LFM2.5 1.2B JP）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2.5-1.2b-jp` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2449.1 [低][カタログ] `hf-lfm2.5-1.2b-jp` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2449.1.1 [低][検証] `hf-lfm2.5-1.2b-jp` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2449.1.2 [低][ライセンス] `hf-lfm2.5-1.2b-jp` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2449.2 [低][カタログ] `hf-lfm2.5-1.2b-jp` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2449.2.1 [低][Python] `hf-lfm2.5-1.2b-jp` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2449.2.2 [低][UI] `hf-lfm2.5-1.2b-jp` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2449.3 [低][検証] `hf-lfm2.5-1.2b-jp` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2449.3.1 [低][テスト] `hf-lfm2.5-1.2b-jp` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2449.3.2 [低][CI] `hf-lfm2.5-1.2b-jp` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2450 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-lfm2-1.2b`（Shisa V2.1 LFM2 1.2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-shisa-v2.1-lfm2-1.2b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2450.1 [低][カタログ] `hf-shisa-v2.1-lfm2-1.2b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2450.1.1 [低][検証] `hf-shisa-v2.1-lfm2-1.2b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2450.1.2 [低][ライセンス] `hf-shisa-v2.1-lfm2-1.2b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2450.2 [低][カタログ] `hf-shisa-v2.1-lfm2-1.2b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2450.2.1 [低][Python] `hf-shisa-v2.1-lfm2-1.2b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2450.2.2 [低][UI] `hf-shisa-v2.1-lfm2-1.2b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2450.3 [低][検証] `hf-shisa-v2.1-lfm2-1.2b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2450.3.1 [低][テスト] `hf-shisa-v2.1-lfm2-1.2b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2450.3.2 [低][CI] `hf-shisa-v2.1-lfm2-1.2b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2451 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-1b`（rinna japanese-gpt 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt-1b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2451.1 [低][カタログ] `hf-japanese-gpt-1b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2451.1.1 [低][検証] `hf-japanese-gpt-1b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2451.1.2 [低][ライセンス] `hf-japanese-gpt-1b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2451.2 [低][カタログ] `hf-japanese-gpt-1b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2451.2.1 [低][Python] `hf-japanese-gpt-1b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2451.2.2 [低][UI] `hf-japanese-gpt-1b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2451.3 [低][検証] `hf-japanese-gpt-1b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2451.3.1 [低][テスト] `hf-japanese-gpt-1b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2451.3.2 [低][CI] `hf-japanese-gpt-1b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2452 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-1b-instruct`（SB Intuitions sarashina2.2 1B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-1b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2452.1 [低][カタログ] `hf-sarashina2.2-1b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2452.1.1 [低][検証] `hf-sarashina2.2-1b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2452.1.2 [低][ライセンス] `hf-sarashina2.2-1b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2452.2 [低][カタログ] `hf-sarashina2.2-1b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2452.2.1 [低][Python] `hf-sarashina2.2-1b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2452.2.2 [低][UI] `hf-sarashina2.2-1b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2452.3 [低][検証] `hf-sarashina2.2-1b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2452.3.1 [低][テスト] `hf-sarashina2.2-1b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2452.3.2 [低][CI] `hf-sarashina2.2-1b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2453 [低][カタログ][検証] カタログモデル `hf-cat-translate-1.4b`（CyberAgent CAT-Translate 1.4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-cat-translate-1.4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2453.1 [低][カタログ] `hf-cat-translate-1.4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2453.1.1 [低][検証] `hf-cat-translate-1.4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2453.1.2 [低][ライセンス] `hf-cat-translate-1.4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2453.2 [低][カタログ] `hf-cat-translate-1.4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2453.2.1 [低][Python] `hf-cat-translate-1.4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2453.2.2 [低][UI] `hf-cat-translate-1.4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2453.3 [低][検証] `hf-cat-translate-1.4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2453.3.1 [低][テスト] `hf-cat-translate-1.4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2453.3.2 [低][CI] `hf-cat-translate-1.4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2454 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-1b`（SB Intuitions sarashina2.2 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-1b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2454.1 [低][カタログ] `hf-sarashina2.2-1b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2454.1.1 [低][検証] `hf-sarashina2.2-1b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2454.1.2 [低][ライセンス] `hf-sarashina2.2-1b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2454.2 [低][カタログ] `hf-sarashina2.2-1b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2454.2.1 [低][Python] `hf-sarashina2.2-1b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2454.2.2 [低][UI] `hf-sarashina2.2-1b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2454.3 [低][検証] `hf-sarashina2.2-1b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2454.3.1 [低][テスト] `hf-sarashina2.2-1b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2454.3.2 [低][CI] `hf-sarashina2.2-1b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2455 [低][カタログ][検証] カタログモデル `hf-sarashina2.1-1b`（SB Intuitions sarashina2.1 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.1-1b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2455.1 [低][カタログ] `hf-sarashina2.1-1b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2455.1.1 [低][検証] `hf-sarashina2.1-1b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2455.1.2 [低][ライセンス] `hf-sarashina2.1-1b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2455.2 [低][カタログ] `hf-sarashina2.1-1b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2455.2.1 [低][Python] `hf-sarashina2.1-1b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2455.2.2 [低][UI] `hf-sarashina2.1-1b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2455.3 [低][検証] `hf-sarashina2.1-1b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2455.3.1 [低][テスト] `hf-sarashina2.1-1b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2455.3.2 [低][CI] `hf-sarashina2.1-1b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2456 [低][カタログ][検証] カタログモデル `hf-gpt-neox-japanese-1.4b`（Stockmark gpt-neox-japanese 1.4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gpt-neox-japanese-1.4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2456.1 [低][カタログ] `hf-gpt-neox-japanese-1.4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2456.1.1 [低][検証] `hf-gpt-neox-japanese-1.4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2456.1.2 [低][ライセンス] `hf-gpt-neox-japanese-1.4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2456.2 [低][カタログ] `hf-gpt-neox-japanese-1.4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2456.2.1 [低][Python] `hf-gpt-neox-japanese-1.4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2456.2.2 [低][UI] `hf-gpt-neox-japanese-1.4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2456.3 [低][検証] `hf-gpt-neox-japanese-1.4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2456.3.1 [低][テスト] `hf-gpt-neox-japanese-1.4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2456.3.2 [低][CI] `hf-gpt-neox-japanese-1.4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2457 [低][カタログ][検証] カタログモデル `hf-tinyswallow-1.5b-instruct`（Sakana AI TinySwallow 1.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-tinyswallow-1.5b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2457.1 [低][カタログ] `hf-tinyswallow-1.5b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2457.1.1 [低][検証] `hf-tinyswallow-1.5b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2457.1.2 [低][ライセンス] `hf-tinyswallow-1.5b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2457.2 [低][カタログ] `hf-tinyswallow-1.5b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2457.2.1 [低][Python] `hf-tinyswallow-1.5b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2457.2.2 [低][UI] `hf-tinyswallow-1.5b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2457.3 [低][検証] `hf-tinyswallow-1.5b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2457.3.1 [低][テスト] `hf-tinyswallow-1.5b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2457.3.2 [低][CI] `hf-tinyswallow-1.5b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2458 [低][カタログ][検証] カタログモデル `hf-rakutenai-2.0-mini`（RakutenAI 2.0 mini）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-rakutenai-2.0-mini` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2458.1 [低][カタログ] `hf-rakutenai-2.0-mini` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2458.1.1 [低][検証] `hf-rakutenai-2.0-mini` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2458.1.2 [低][ライセンス] `hf-rakutenai-2.0-mini` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2458.2 [低][カタログ] `hf-rakutenai-2.0-mini` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2458.2.1 [低][Python] `hf-rakutenai-2.0-mini` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2458.2.2 [低][UI] `hf-rakutenai-2.0-mini` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2458.3 [低][検証] `hf-rakutenai-2.0-mini` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2458.3.1 [低][テスト] `hf-rakutenai-2.0-mini` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2458.3.2 [低][CI] `hf-rakutenai-2.0-mini` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2459 [低][カタログ][検証] カタログモデル `hf-rakutenai-2.0-mini-instruct`（RakutenAI 2.0 mini instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-rakutenai-2.0-mini-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2459.1 [低][カタログ] `hf-rakutenai-2.0-mini-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2459.1.1 [低][検証] `hf-rakutenai-2.0-mini-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2459.1.2 [低][ライセンス] `hf-rakutenai-2.0-mini-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2459.2 [低][カタログ] `hf-rakutenai-2.0-mini-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2459.2.1 [低][Python] `hf-rakutenai-2.0-mini-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2459.2.2 [低][UI] `hf-rakutenai-2.0-mini-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2459.3 [低][検証] `hf-rakutenai-2.0-mini-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2459.3.1 [低][テスト] `hf-rakutenai-2.0-mini-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2459.3.2 [低][CI] `hf-rakutenai-2.0-mini-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2460 [低][カタログ][検証] カタログモデル `hf-tinyswallow-1.5b`（Sakana AI TinySwallow 1.5B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-tinyswallow-1.5b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2460.1 [低][カタログ] `hf-tinyswallow-1.5b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2460.1.1 [低][検証] `hf-tinyswallow-1.5b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2460.1.2 [低][ライセンス] `hf-tinyswallow-1.5b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2460.2 [低][カタログ] `hf-tinyswallow-1.5b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2460.2.1 [低][Python] `hf-tinyswallow-1.5b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2460.2.2 [低][UI] `hf-tinyswallow-1.5b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2460.3 [低][検証] `hf-tinyswallow-1.5b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2460.3.1 [低][テスト] `hf-tinyswallow-1.5b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2460.3.2 [低][CI] `hf-tinyswallow-1.5b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2461 [低][カタログ][検証] カタログモデル `hf-qwen2.5-1.5b-instruct`（Alibaba Qwen2.5 1.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen2.5-1.5b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2461.1 [低][カタログ] `hf-qwen2.5-1.5b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2461.1.1 [低][検証] `hf-qwen2.5-1.5b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2461.1.2 [低][ライセンス] `hf-qwen2.5-1.5b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2461.2 [低][カタログ] `hf-qwen2.5-1.5b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2461.2.1 [低][Python] `hf-qwen2.5-1.5b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2461.2.2 [低][UI] `hf-qwen2.5-1.5b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2461.3 [低][検証] `hf-qwen2.5-1.5b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2461.3.1 [低][テスト] `hf-qwen2.5-1.5b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2461.3.2 [低][CI] `hf-qwen2.5-1.5b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2462 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-2b-q2`（PFN PLaMo 3 Translate 2B (2-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-translate-2b-q2` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2462.1 [低][カタログ] `hf-plamo-3-translate-2b-q2` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2462.1.1 [低][検証] `hf-plamo-3-translate-2b-q2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2462.1.2 [低][ライセンス] `hf-plamo-3-translate-2b-q2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2462.2 [低][カタログ] `hf-plamo-3-translate-2b-q2` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2462.2.1 [低][Python] `hf-plamo-3-translate-2b-q2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2462.2.2 [低][UI] `hf-plamo-3-translate-2b-q2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2462.3 [低][検証] `hf-plamo-3-translate-2b-q2` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2462.3.1 [低][テスト] `hf-plamo-3-translate-2b-q2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2462.3.2 [低][CI] `hf-plamo-3-translate-2b-q2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2463 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-1.7b`（LINE japanese-large-lm 1.7B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-large-lm-1.7b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2463.1 [低][カタログ] `hf-japanese-large-lm-1.7b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2463.1.1 [低][検証] `hf-japanese-large-lm-1.7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2463.1.2 [低][ライセンス] `hf-japanese-large-lm-1.7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2463.2 [低][カタログ] `hf-japanese-large-lm-1.7b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2463.2.1 [低][Python] `hf-japanese-large-lm-1.7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2463.2.2 [低][UI] `hf-japanese-large-lm-1.7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2463.3 [低][検証] `hf-japanese-large-lm-1.7b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2463.3.1 [低][テスト] `hf-japanese-large-lm-1.7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2463.3.2 [低][CI] `hf-japanese-large-lm-1.7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2464 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-1.7b-instruction-sft`（LINE japanese-large-lm 1.7B instruction-sft）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-large-lm-1.7b-instruction-sft` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2464.1 [低][カタログ] `hf-japanese-large-lm-1.7b-instruction-sft` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2464.1.1 [低][検証] `hf-japanese-large-lm-1.7b-instruction-sft` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2464.1.2 [低][ライセンス] `hf-japanese-large-lm-1.7b-instruction-sft` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2464.2 [低][カタログ] `hf-japanese-large-lm-1.7b-instruction-sft` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2464.2.1 [低][Python] `hf-japanese-large-lm-1.7b-instruction-sft` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2464.2.2 [低][UI] `hf-japanese-large-lm-1.7b-instruction-sft` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2464.3 [低][検証] `hf-japanese-large-lm-1.7b-instruction-sft` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2464.3.1 [低][テスト] `hf-japanese-large-lm-1.7b-instruction-sft` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2464.3.2 [低][CI] `hf-japanese-large-lm-1.7b-instruction-sft` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2465 [低][カタログ][検証] カタログモデル `hf-eurollm-1.7b-instruct`（EuroLLM 1.7B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-eurollm-1.7b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2465.1 [低][カタログ] `hf-eurollm-1.7b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2465.1.1 [低][検証] `hf-eurollm-1.7b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2465.1.2 [低][ライセンス] `hf-eurollm-1.7b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2465.2 [低][カタログ] `hf-eurollm-1.7b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2465.2.1 [低][Python] `hf-eurollm-1.7b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2465.2.2 [低][UI] `hf-eurollm-1.7b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2465.3 [低][検証] `hf-eurollm-1.7b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2465.3.1 [低][テスト] `hf-eurollm-1.7b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2465.3.2 [低][CI] `hf-eurollm-1.7b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2466 [低][カタログ][検証] カタログモデル `hf-qwen3-1.7b-thinking`（Alibaba Qwen3 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-1.7b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2466.1 [低][カタログ] `hf-qwen3-1.7b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2466.1.1 [低][検証] `hf-qwen3-1.7b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2466.1.2 [低][ライセンス] `hf-qwen3-1.7b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2466.2 [低][カタログ] `hf-qwen3-1.7b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2466.2.1 [低][Python] `hf-qwen3-1.7b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2466.2.2 [低][UI] `hf-qwen3-1.7b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2466.3 [低][検証] `hf-qwen3-1.7b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2466.3.1 [低][テスト] `hf-qwen3-1.7b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2466.3.2 [低][CI] `hf-qwen3-1.7b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2467 [低][カタログ][検証] カタログモデル `hf-qwen3-1.7b`（Alibaba Qwen3 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-1.7b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2467.1 [低][カタログ] `hf-qwen3-1.7b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2467.1.1 [低][検証] `hf-qwen3-1.7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2467.1.2 [低][ライセンス] `hf-qwen3-1.7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2467.2 [低][カタログ] `hf-qwen3-1.7b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2467.2.1 [低][Python] `hf-qwen3-1.7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2467.2.2 [低][UI] `hf-qwen3-1.7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2467.3 [低][検証] `hf-qwen3-1.7b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2467.3.1 [低][テスト] `hf-qwen3-1.7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2467.3.2 [低][CI] `hf-qwen3-1.7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2468 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-1.7b-thinking`（Spark-X2.5 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.5-1.7b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2468.1 [低][カタログ] `hf-spark-x2.5-1.7b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2468.1.1 [低][検証] `hf-spark-x2.5-1.7b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2468.1.2 [低][ライセンス] `hf-spark-x2.5-1.7b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2468.2 [低][カタログ] `hf-spark-x2.5-1.7b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2468.2.1 [低][Python] `hf-spark-x2.5-1.7b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2468.2.2 [低][UI] `hf-spark-x2.5-1.7b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2468.3 [低][検証] `hf-spark-x2.5-1.7b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2468.3.1 [低][テスト] `hf-spark-x2.5-1.7b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2468.3.2 [低][CI] `hf-spark-x2.5-1.7b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2469 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-1.7b`（Spark-X2.5 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.5-1.7b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2469.1 [低][カタログ] `hf-spark-x2.5-1.7b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2469.1.1 [低][検証] `hf-spark-x2.5-1.7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2469.1.2 [低][ライセンス] `hf-spark-x2.5-1.7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2469.2 [低][カタログ] `hf-spark-x2.5-1.7b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2469.2.1 [低][Python] `hf-spark-x2.5-1.7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2469.2.2 [低][UI] `hf-spark-x2.5-1.7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2469.3 [低][検証] `hf-spark-x2.5-1.7b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2469.3.1 [低][テスト] `hf-spark-x2.5-1.7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2469.3.2 [低][CI] `hf-spark-x2.5-1.7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2470 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-1.7b-thinking`（Spark-X2.6 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.6-1.7b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2470.1 [低][カタログ] `hf-spark-x2.6-1.7b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2470.1.1 [低][検証] `hf-spark-x2.6-1.7b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2470.1.2 [低][ライセンス] `hf-spark-x2.6-1.7b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2470.2 [低][カタログ] `hf-spark-x2.6-1.7b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2470.2.1 [低][Python] `hf-spark-x2.6-1.7b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2470.2.2 [低][UI] `hf-spark-x2.6-1.7b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2470.3 [低][検証] `hf-spark-x2.6-1.7b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2470.3.1 [低][テスト] `hf-spark-x2.6-1.7b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2470.3.2 [低][CI] `hf-spark-x2.6-1.7b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2471 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-1.7b`（Spark-X2.6 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.6-1.7b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2471.1 [低][カタログ] `hf-spark-x2.6-1.7b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2471.1.1 [低][検証] `hf-spark-x2.6-1.7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2471.1.2 [低][ライセンス] `hf-spark-x2.6-1.7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2471.2 [低][カタログ] `hf-spark-x2.6-1.7b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2471.2.1 [低][Python] `hf-spark-x2.6-1.7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2471.2.2 [低][UI] `hf-spark-x2.6-1.7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2471.3 [低][検証] `hf-spark-x2.6-1.7b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2471.3.1 [低][テスト] `hf-spark-x2.6-1.7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2471.3.2 [低][CI] `hf-spark-x2.6-1.7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2472 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-qwen-1.5b-multilingual`（Lightblue DeepSeek-R1 Distill Qwen 1.5B Multilingual）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-deepseek-r1-qwen-1.5b-multilingual` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2472.1 [低][カタログ] `hf-deepseek-r1-qwen-1.5b-multilingual` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2472.1.1 [低][検証] `hf-deepseek-r1-qwen-1.5b-multilingual` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2472.1.2 [低][ライセンス] `hf-deepseek-r1-qwen-1.5b-multilingual` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2472.2 [低][カタログ] `hf-deepseek-r1-qwen-1.5b-multilingual` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2472.2.1 [低][Python] `hf-deepseek-r1-qwen-1.5b-multilingual` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2472.2.2 [低][UI] `hf-deepseek-r1-qwen-1.5b-multilingual` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2472.3 [低][検証] `hf-deepseek-r1-qwen-1.5b-multilingual` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2472.3.1 [低][テスト] `hf-deepseek-r1-qwen-1.5b-multilingual` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2472.3.2 [低][CI] `hf-deepseek-r1-qwen-1.5b-multilingual` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2473 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-1.8b-instruct3`（llm-jp-3 1.8B instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-1.8b-instruct3` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2473.1 [低][カタログ] `hf-llm-jp-3-1.8b-instruct3` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2473.1.1 [低][検証] `hf-llm-jp-3-1.8b-instruct3` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2473.1.2 [低][ライセンス] `hf-llm-jp-3-1.8b-instruct3` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2473.2 [低][カタログ] `hf-llm-jp-3-1.8b-instruct3` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2473.2.1 [低][Python] `hf-llm-jp-3-1.8b-instruct3` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2473.2.2 [低][UI] `hf-llm-jp-3-1.8b-instruct3` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2473.3 [低][検証] `hf-llm-jp-3-1.8b-instruct3` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2473.3.1 [低][テスト] `hf-llm-jp-3-1.8b-instruct3` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2473.3.2 [低][CI] `hf-llm-jp-3-1.8b-instruct3` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2474 [低][カタログ][検証] カタログモデル `hf-llm-jp-3.1-1.8b-instruct4`（llm-jp-3.1 1.8B instruct4）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3.1-1.8b-instruct4` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2474.1 [低][カタログ] `hf-llm-jp-3.1-1.8b-instruct4` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2474.1.1 [低][検証] `hf-llm-jp-3.1-1.8b-instruct4` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2474.1.2 [低][ライセンス] `hf-llm-jp-3.1-1.8b-instruct4` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2474.2 [低][カタログ] `hf-llm-jp-3.1-1.8b-instruct4` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2474.2.1 [低][Python] `hf-llm-jp-3.1-1.8b-instruct4` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2474.2.2 [低][UI] `hf-llm-jp-3.1-1.8b-instruct4` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2474.3 [低][検証] `hf-llm-jp-3.1-1.8b-instruct4` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2474.3.1 [低][テスト] `hf-llm-jp-3.1-1.8b-instruct4` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2474.3.2 [低][CI] `hf-llm-jp-3.1-1.8b-instruct4` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2475 [低][カタログ][検証] カタログモデル `hf-qwen3.5-2b-thinking`（Alibaba Qwen3.5 2B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-2b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2475.1 [低][カタログ] `hf-qwen3.5-2b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2475.1.1 [低][検証] `hf-qwen3.5-2b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2475.1.2 [低][ライセンス] `hf-qwen3.5-2b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2475.2 [低][カタログ] `hf-qwen3.5-2b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2475.2.1 [低][Python] `hf-qwen3.5-2b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2475.2.2 [低][UI] `hf-qwen3.5-2b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2475.3 [低][検証] `hf-qwen3.5-2b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2475.3.1 [低][テスト] `hf-qwen3.5-2b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2475.3.2 [低][CI] `hf-qwen3.5-2b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2476 [低][カタログ][検証] カタログモデル `hf-qwen3.5-2b`（Alibaba Qwen3.5 2B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-2b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2476.1 [低][カタログ] `hf-qwen3.5-2b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2476.1.1 [低][検証] `hf-qwen3.5-2b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2476.1.2 [低][ライセンス] `hf-qwen3.5-2b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2476.2 [低][カタログ] `hf-qwen3.5-2b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2476.2.1 [低][Python] `hf-qwen3.5-2b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2476.2.2 [低][UI] `hf-qwen3.5-2b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2476.3 [低][検証] `hf-qwen3.5-2b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2476.3.1 [低][テスト] `hf-qwen3.5-2b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2476.3.2 [低][CI] `hf-qwen3.5-2b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2477 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-8b`（Prism ML Ternary Bonsai 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ternary-bonsai-8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2477.1 [低][カタログ] `hf-ternary-bonsai-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2477.1.1 [低][検証] `hf-ternary-bonsai-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2477.1.2 [低][ライセンス] `hf-ternary-bonsai-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2477.2 [低][カタログ] `hf-ternary-bonsai-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2477.2.1 [低][Python] `hf-ternary-bonsai-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2477.2.2 [低][UI] `hf-ternary-bonsai-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2477.3 [低][検証] `hf-ternary-bonsai-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2477.3.1 [低][テスト] `hf-ternary-bonsai-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2477.3.2 [低][CI] `hf-ternary-bonsai-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2478 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-2b`（PFN PLaMo 3 Translate 2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-translate-2b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2478.1 [低][カタログ] `hf-plamo-3-translate-2b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2478.1.1 [低][検証] `hf-plamo-3-translate-2b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2478.1.2 [低][ライセンス] `hf-plamo-3-translate-2b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2478.2 [低][カタログ] `hf-plamo-3-translate-2b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2478.2.1 [低][Python] `hf-plamo-3-translate-2b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2478.2.2 [低][UI] `hf-plamo-3-translate-2b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2478.3 [低][検証] `hf-plamo-3-translate-2b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2478.3.1 [低][テスト] `hf-plamo-3-translate-2b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2478.3.2 [低][CI] `hf-plamo-3-translate-2b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2479 [低][カタログ][検証] カタログモデル `hf-gemma-4-e2b`（Google Gemma 4 E2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-4-e2b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2479.1 [低][カタログ] `hf-gemma-4-e2b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2479.1.1 [低][検証] `hf-gemma-4-e2b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2479.1.2 [低][ライセンス] `hf-gemma-4-e2b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2479.2 [低][カタログ] `hf-gemma-4-e2b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2479.2.1 [低][Python] `hf-gemma-4-e2b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2479.2.2 [低][UI] `hf-gemma-4-e2b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2479.3 [低][検証] `hf-gemma-4-e2b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2479.3.1 [低][テスト] `hf-gemma-4-e2b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2479.3.2 [低][CI] `hf-gemma-4-e2b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2480 [低][カタログ][検証] カタログモデル `hf-plamo-3-nict-2b-base`（PFN PLaMo 3 NICT 2B base）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-nict-2b-base` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2480.1 [低][カタログ] `hf-plamo-3-nict-2b-base` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2480.1.1 [低][検証] `hf-plamo-3-nict-2b-base` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2480.1.2 [低][ライセンス] `hf-plamo-3-nict-2b-base` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2480.2 [低][カタログ] `hf-plamo-3-nict-2b-base` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2480.2.1 [低][Python] `hf-plamo-3-nict-2b-base` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2480.2.2 [低][UI] `hf-plamo-3-nict-2b-base` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2480.3 [低][検証] `hf-plamo-3-nict-2b-base` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2480.3.1 [低][テスト] `hf-plamo-3-nict-2b-base` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2480.3.2 [低][CI] `hf-plamo-3-nict-2b-base` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2481 [低][カタログ][検証] カタログモデル `hf-gemma-2-2b-jpn`（Google Gemma 2 2B JPN）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-2-2b-jpn` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2481.1 [低][カタログ] `hf-gemma-2-2b-jpn` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2481.1.1 [低][検証] `hf-gemma-2-2b-jpn` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2481.1.2 [低][ライセンス] `hf-gemma-2-2b-jpn` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2481.2 [低][カタログ] `hf-gemma-2-2b-jpn` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2481.2.1 [低][Python] `hf-gemma-2-2b-jpn` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2481.2.2 [低][UI] `hf-gemma-2-2b-jpn` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2481.3 [低][検証] `hf-gemma-2-2b-jpn` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2481.3.1 [低][テスト] `hf-gemma-2-2b-jpn` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2481.3.2 [低][CI] `hf-gemma-2-2b-jpn` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2482 [低][カタログ][検証] カタログモデル `hf-lfm2.5-2.6b`（Liquid AI LFM2.5 2.6B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2.5-2.6b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2482.1 [低][カタログ] `hf-lfm2.5-2.6b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2482.1.1 [低][検証] `hf-lfm2.5-2.6b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2482.1.2 [低][ライセンス] `hf-lfm2.5-2.6b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2482.2 [低][カタログ] `hf-lfm2.5-2.6b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2482.2.1 [低][Python] `hf-lfm2.5-2.6b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2482.2.2 [低][UI] `hf-lfm2.5-2.6b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2482.3 [低][検証] `hf-lfm2.5-2.6b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2482.3.1 [低][テスト] `hf-lfm2.5-2.6b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2482.3.2 [低][CI] `hf-lfm2.5-2.6b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2483 [低][カタログ][検証] カタログモデル `hf-qwen2.5-3b-instruct`（Alibaba Qwen2.5 3B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen2.5-3b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2483.1 [低][カタログ] `hf-qwen2.5-3b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2483.1.1 [低][検証] `hf-qwen2.5-3b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2483.1.2 [低][ライセンス] `hf-qwen2.5-3b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2483.2 [低][カタログ] `hf-qwen2.5-3b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2483.2.1 [低][Python] `hf-qwen2.5-3b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2483.2.2 [低][UI] `hf-qwen2.5-3b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2483.3 [低][検証] `hf-qwen2.5-3b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2483.3.1 [低][テスト] `hf-qwen2.5-3b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2483.3.2 [低][CI] `hf-qwen2.5-3b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2484 [低][カタログ][検証] カタログモデル `hf-smollm3-3b-thinking`（Hugging Face SmolLM3 3B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-smollm3-3b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2484.1 [低][カタログ] `hf-smollm3-3b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2484.1.1 [低][検証] `hf-smollm3-3b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2484.1.2 [低][ライセンス] `hf-smollm3-3b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2484.2 [低][カタログ] `hf-smollm3-3b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2484.2.1 [低][Python] `hf-smollm3-3b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2484.2.2 [低][UI] `hf-smollm3-3b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2484.3 [低][検証] `hf-smollm3-3b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2484.3.1 [低][テスト] `hf-smollm3-3b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2484.3.2 [低][CI] `hf-smollm3-3b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2485 [低][カタログ][検証] カタログモデル `hf-smollm3-3b`（Hugging Face SmolLM3 3B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-smollm3-3b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2485.1 [低][カタログ] `hf-smollm3-3b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2485.1.1 [低][検証] `hf-smollm3-3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2485.1.2 [低][ライセンス] `hf-smollm3-3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2485.2 [低][カタログ] `hf-smollm3-3b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2485.2.1 [低][Python] `hf-smollm3-3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2485.2.2 [低][UI] `hf-smollm3-3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2485.3 [低][検証] `hf-smollm3-3b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2485.3.1 [低][テスト] `hf-smollm3-3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2485.3.2 [低][CI] `hf-smollm3-3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2486 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-llama3.2-3b`（Llama 3.2 Shisa V2.1 3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-shisa-v2.1-llama3.2-3b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2486.1 [低][カタログ] `hf-shisa-v2.1-llama3.2-3b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2486.1.1 [低][検証] `hf-shisa-v2.1-llama3.2-3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2486.1.2 [低][ライセンス] `hf-shisa-v2.1-llama3.2-3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2486.2 [低][カタログ] `hf-shisa-v2.1-llama3.2-3b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2486.2.1 [低][Python] `hf-shisa-v2.1-llama3.2-3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2486.2.2 [低][UI] `hf-shisa-v2.1-llama3.2-3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2486.3 [低][検証] `hf-shisa-v2.1-llama3.2-3b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2486.3.1 [低][テスト] `hf-shisa-v2.1-llama3.2-3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2486.3.2 [低][CI] `hf-shisa-v2.1-llama3.2-3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2487 [低][カタログ][検証] カタログモデル `hf-ezo-llama-3.2-3b-instruct-dpoe`（AXCXEPT EZO Llama 3.2 3B Instruct dpoE）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ezo-llama-3.2-3b-instruct-dpoe` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2487.1 [低][カタログ] `hf-ezo-llama-3.2-3b-instruct-dpoe` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2487.1.1 [低][検証] `hf-ezo-llama-3.2-3b-instruct-dpoe` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2487.1.2 [低][ライセンス] `hf-ezo-llama-3.2-3b-instruct-dpoe` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2487.2 [低][カタログ] `hf-ezo-llama-3.2-3b-instruct-dpoe` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2487.2.1 [低][Python] `hf-ezo-llama-3.2-3b-instruct-dpoe` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2487.2.2 [低][UI] `hf-ezo-llama-3.2-3b-instruct-dpoe` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2487.3 [低][検証] `hf-ezo-llama-3.2-3b-instruct-dpoe` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2487.3.1 [低][テスト] `hf-ezo-llama-3.2-3b-instruct-dpoe` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2487.3.2 [低][CI] `hf-ezo-llama-3.2-3b-instruct-dpoe` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2488 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-3b`（SB Intuitions sarashina2.2 3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-3b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2488.1 [低][カタログ] `hf-sarashina2.2-3b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2488.1.1 [低][検証] `hf-sarashina2.2-3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2488.1.2 [低][ライセンス] `hf-sarashina2.2-3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2488.2 [低][カタログ] `hf-sarashina2.2-3b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2488.2.1 [低][Python] `hf-sarashina2.2-3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2488.2.2 [低][UI] `hf-sarashina2.2-3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2488.3 [低][検証] `hf-sarashina2.2-3b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2488.3.1 [低][テスト] `hf-sarashina2.2-3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2488.3.2 [低][CI] `hf-sarashina2.2-3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2489 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-3b-instruct`（SB Intuitions sarashina2.2 3B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-3b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2489.1 [低][カタログ] `hf-sarashina2.2-3b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2489.1.1 [低][検証] `hf-sarashina2.2-3b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2489.1.2 [低][ライセンス] `hf-sarashina2.2-3b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2489.2 [低][カタログ] `hf-sarashina2.2-3b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2489.2.1 [低][Python] `hf-sarashina2.2-3b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2489.2.2 [低][UI] `hf-sarashina2.2-3b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2489.3 [低][検証] `hf-sarashina2.2-3b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2489.3.1 [低][テスト] `hf-sarashina2.2-3b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2489.3.2 [低][CI] `hf-sarashina2.2-3b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2490 [低][カタログ][検証] カタログモデル `hf-cat-translate-3.3b`（CyberAgent CAT-Translate 3.3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-cat-translate-3.3b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2490.1 [低][カタログ] `hf-cat-translate-3.3b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2490.1.1 [低][検証] `hf-cat-translate-3.3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2490.1.2 [低][ライセンス] `hf-cat-translate-3.3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2490.2 [低][カタログ] `hf-cat-translate-3.3b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2490.2.1 [低][Python] `hf-cat-translate-3.3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2490.2.2 [低][UI] `hf-cat-translate-3.3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2490.3 [低][検証] `hf-cat-translate-3.3b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2490.3.1 [低][テスト] `hf-cat-translate-3.3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2490.3.2 [低][CI] `hf-cat-translate-3.3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2491 [低][カタログ][検証] カタログモデル `hf-bonsai-27b-thinking`（Prism ML Bonsai 27B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-bonsai-27b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2491.1 [低][カタログ] `hf-bonsai-27b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2491.1.1 [低][検証] `hf-bonsai-27b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2491.1.2 [低][ライセンス] `hf-bonsai-27b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2491.2 [低][カタログ] `hf-bonsai-27b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2491.2.1 [低][Python] `hf-bonsai-27b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2491.2.2 [低][UI] `hf-bonsai-27b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2491.3 [低][検証] `hf-bonsai-27b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2491.3.1 [低][テスト] `hf-bonsai-27b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2491.3.2 [低][CI] `hf-bonsai-27b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2492 [低][カタログ][検証] カタログモデル `hf-bonsai-27b`（Prism ML Bonsai 27B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-bonsai-27b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2492.1 [低][カタログ] `hf-bonsai-27b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2492.1.1 [低][検証] `hf-bonsai-27b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2492.1.2 [低][ライセンス] `hf-bonsai-27b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2492.2 [低][カタログ] `hf-bonsai-27b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2492.2.1 [低][Python] `hf-bonsai-27b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2492.2.2 [低][UI] `hf-bonsai-27b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2492.3 [低][検証] `hf-bonsai-27b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2492.3.1 [低][テスト] `hf-bonsai-27b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2492.3.2 [低][CI] `hf-bonsai-27b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2493 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-3.6b`（LINE japanese-large-lm 3.6B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-large-lm-3.6b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2493.1 [低][カタログ] `hf-japanese-large-lm-3.6b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2493.1.1 [低][検証] `hf-japanese-large-lm-3.6b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2493.1.2 [低][ライセンス] `hf-japanese-large-lm-3.6b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2493.2 [低][カタログ] `hf-japanese-large-lm-3.6b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2493.2.1 [低][Python] `hf-japanese-large-lm-3.6b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2493.2.2 [低][UI] `hf-japanese-large-lm-3.6b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2493.3 [低][検証] `hf-japanese-large-lm-3.6b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2493.3.1 [低][テスト] `hf-japanese-large-lm-3.6b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2493.3.2 [低][CI] `hf-japanese-large-lm-3.6b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2494 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-3.6b-instruction-sft`（LINE japanese-large-lm 3.6B instruction-sft）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-large-lm-3.6b-instruction-sft` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2494.1 [低][カタログ] `hf-japanese-large-lm-3.6b-instruction-sft` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2494.1.1 [低][検証] `hf-japanese-large-lm-3.6b-instruction-sft` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2494.1.2 [低][ライセンス] `hf-japanese-large-lm-3.6b-instruction-sft` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2494.2 [低][カタログ] `hf-japanese-large-lm-3.6b-instruction-sft` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2494.2.1 [低][Python] `hf-japanese-large-lm-3.6b-instruction-sft` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2494.2.2 [低][UI] `hf-japanese-large-lm-3.6b-instruction-sft` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2494.3 [低][検証] `hf-japanese-large-lm-3.6b-instruction-sft` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2494.3.1 [低][テスト] `hf-japanese-large-lm-3.6b-instruction-sft` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2494.3.2 [低][CI] `hf-japanese-large-lm-3.6b-instruction-sft` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2495 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-neox-3.6b-instruction-ppo`（rinna japanese-gpt-neox 3.6B instruction-ppo）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt-neox-3.6b-instruction-ppo` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2495.1 [低][カタログ] `hf-japanese-gpt-neox-3.6b-instruction-ppo` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2495.1.1 [低][検証] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2495.1.2 [低][ライセンス] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2495.2 [低][カタログ] `hf-japanese-gpt-neox-3.6b-instruction-ppo` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2495.2.1 [低][Python] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2495.2.2 [低][UI] `hf-japanese-gpt-neox-3.6b-instruction-ppo` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2495.3 [低][検証] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2495.3.1 [低][テスト] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2495.3.2 [低][CI] `hf-japanese-gpt-neox-3.6b-instruction-ppo` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2496 [低][カタログ][検証] カタログモデル `hf-granite-4.2-3b-thinking`（IBM Granite 4.2 3B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-granite-4.2-3b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2496.1 [低][カタログ] `hf-granite-4.2-3b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2496.1.1 [低][検証] `hf-granite-4.2-3b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2496.1.2 [低][ライセンス] `hf-granite-4.2-3b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2496.2 [低][カタログ] `hf-granite-4.2-3b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2496.2.1 [低][Python] `hf-granite-4.2-3b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2496.2.2 [低][UI] `hf-granite-4.2-3b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2496.3 [低][検証] `hf-granite-4.2-3b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2496.3.1 [低][テスト] `hf-granite-4.2-3b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2496.3.2 [低][CI] `hf-granite-4.2-3b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2497 [低][カタログ][検証] カタログモデル `hf-granite-4.2-3b`（IBM Granite 4.2 3B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-granite-4.2-3b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2497.1 [低][カタログ] `hf-granite-4.2-3b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2497.1.1 [低][検証] `hf-granite-4.2-3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2497.1.2 [低][ライセンス] `hf-granite-4.2-3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2497.2 [低][カタログ] `hf-granite-4.2-3b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2497.2.1 [低][Python] `hf-granite-4.2-3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2497.2.2 [低][UI] `hf-granite-4.2-3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2497.3 [低][検証] `hf-granite-4.2-3b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2497.3.1 [低][テスト] `hf-granite-4.2-3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2497.3.2 [低][CI] `hf-granite-4.2-3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2498 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct3`（llm-jp-3 3.7B instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-3.7b-instruct3` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2498.1 [低][カタログ] `hf-llm-jp-3-3.7b-instruct3` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2498.1.1 [低][検証] `hf-llm-jp-3-3.7b-instruct3` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2498.1.2 [低][ライセンス] `hf-llm-jp-3-3.7b-instruct3` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2498.2 [低][カタログ] `hf-llm-jp-3-3.7b-instruct3` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2498.2.1 [低][Python] `hf-llm-jp-3-3.7b-instruct3` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2498.2.2 [低][UI] `hf-llm-jp-3-3.7b-instruct3` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2498.3 [低][検証] `hf-llm-jp-3-3.7b-instruct3` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2498.3.1 [低][テスト] `hf-llm-jp-3-3.7b-instruct3` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2498.3.2 [低][CI] `hf-llm-jp-3-3.7b-instruct3` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2499 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct-ezo-common`（AXCXEPT llm-jp-3 3.7B instruct EZO Common）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-3.7b-instruct-ezo-common` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2499.1 [低][カタログ] `hf-llm-jp-3-3.7b-instruct-ezo-common` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2499.1.1 [低][検証] `hf-llm-jp-3-3.7b-instruct-ezo-common` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2499.1.2 [低][ライセンス] `hf-llm-jp-3-3.7b-instruct-ezo-common` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2499.2 [低][カタログ] `hf-llm-jp-3-3.7b-instruct-ezo-common` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2499.2.1 [低][Python] `hf-llm-jp-3-3.7b-instruct-ezo-common` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2499.2.2 [低][UI] `hf-llm-jp-3-3.7b-instruct-ezo-common` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2499.3 [低][検証] `hf-llm-jp-3-3.7b-instruct-ezo-common` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2499.3.1 [低][テスト] `hf-llm-jp-3-3.7b-instruct-ezo-common` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2499.3.2 [低][CI] `hf-llm-jp-3-3.7b-instruct-ezo-common` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2500 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct-ezo-humanities`（AXCXEPT llm-jp-3 3.7B instruct EZO Humanities）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-3.7b-instruct-ezo-humanities` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2500.1 [低][カタログ] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2500.1.1 [低][検証] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2500.1.2 [低][ライセンス] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2500.2 [低][カタログ] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2500.2.1 [低][Python] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2500.2.2 [低][UI] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2500.3 [低][検証] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2500.3.1 [低][テスト] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2500.3.2 [低][CI] `hf-llm-jp-3-3.7b-instruct-ezo-humanities` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2501 [低][カタログ][検証] カタログモデル `hf-phi-4-mini-instruct`（Microsoft Phi-4 mini Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-phi-4-mini-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2501.1 [低][カタログ] `hf-phi-4-mini-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2501.1.1 [低][検証] `hf-phi-4-mini-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2501.1.2 [低][ライセンス] `hf-phi-4-mini-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2501.2 [低][カタログ] `hf-phi-4-mini-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2501.2.1 [低][Python] `hf-phi-4-mini-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2501.2.2 [低][UI] `hf-phi-4-mini-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2501.3 [低][検証] `hf-phi-4-mini-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2501.3.1 [低][テスト] `hf-phi-4-mini-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2501.3.2 [低][CI] `hf-phi-4-mini-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2502 [低][カタログ][検証] カタログモデル `hf-gemma-3-4b`（Google Gemma 3 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-3-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2502.1 [低][カタログ] `hf-gemma-3-4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2502.1.1 [低][検証] `hf-gemma-3-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2502.1.2 [低][ライセンス] `hf-gemma-3-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2502.2 [低][カタログ] `hf-gemma-3-4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2502.2.1 [低][Python] `hf-gemma-3-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2502.2.2 [低][UI] `hf-gemma-3-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2502.3 [低][検証] `hf-gemma-3-4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2502.3.1 [低][テスト] `hf-gemma-3-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2502.3.2 [低][CI] `hf-gemma-3-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2503 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-thinking`（Alibaba Qwen3 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2503.1 [低][カタログ] `hf-qwen3-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2503.1.1 [低][検証] `hf-qwen3-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2503.1.2 [低][ライセンス] `hf-qwen3-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2503.2 [低][カタログ] `hf-qwen3-4b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2503.2.1 [低][Python] `hf-qwen3-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2503.2.2 [低][UI] `hf-qwen3-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2503.3 [低][検証] `hf-qwen3-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2503.3.1 [低][テスト] `hf-qwen3-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2503.3.2 [低][CI] `hf-qwen3-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2504 [低][カタログ][検証] カタログモデル `hf-qwen3-4b`（Alibaba Qwen3 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2504.1 [低][カタログ] `hf-qwen3-4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2504.1.1 [低][検証] `hf-qwen3-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2504.1.2 [低][ライセンス] `hf-qwen3-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2504.2 [低][カタログ] `hf-qwen3-4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2504.2.1 [低][Python] `hf-qwen3-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2504.2.2 [低][UI] `hf-qwen3-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2504.3 [低][検証] `hf-qwen3-4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2504.3.1 [低][テスト] `hf-qwen3-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2504.3.2 [低][CI] `hf-qwen3-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2505 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-instruct-2507`（Alibaba Qwen3 4B Instruct 2507）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-4b-instruct-2507` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2505.1 [低][カタログ] `hf-qwen3-4b-instruct-2507` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2505.1.1 [低][検証] `hf-qwen3-4b-instruct-2507` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2505.1.2 [低][ライセンス] `hf-qwen3-4b-instruct-2507` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2505.2 [低][カタログ] `hf-qwen3-4b-instruct-2507` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2505.2.1 [低][Python] `hf-qwen3-4b-instruct-2507` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2505.2.2 [低][UI] `hf-qwen3-4b-instruct-2507` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2505.3 [低][検証] `hf-qwen3-4b-instruct-2507` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2505.3.1 [低][テスト] `hf-qwen3-4b-instruct-2507` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2505.3.2 [低][CI] `hf-qwen3-4b-instruct-2507` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2506 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-thinking-2507`（Alibaba Qwen3 4B Thinking 2507）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-4b-thinking-2507` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2506.1 [低][カタログ] `hf-qwen3-4b-thinking-2507` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2506.1.1 [低][検証] `hf-qwen3-4b-thinking-2507` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2506.1.2 [低][ライセンス] `hf-qwen3-4b-thinking-2507` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2506.2 [低][カタログ] `hf-qwen3-4b-thinking-2507` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2506.2.1 [低][Python] `hf-qwen3-4b-thinking-2507` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2506.2.2 [低][UI] `hf-qwen3-4b-thinking-2507` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2506.3 [低][検証] `hf-qwen3-4b-thinking-2507` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2506.3.1 [低][テスト] `hf-qwen3-4b-thinking-2507` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2506.3.2 [低][CI] `hf-qwen3-4b-thinking-2507` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2507 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b-thinking`（Spark-X2.5 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.5-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2507.1 [低][カタログ] `hf-spark-x2.5-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2507.1.1 [低][検証] `hf-spark-x2.5-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2507.1.2 [低][ライセンス] `hf-spark-x2.5-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2507.2 [低][カタログ] `hf-spark-x2.5-4b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2507.2.1 [低][Python] `hf-spark-x2.5-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2507.2.2 [低][UI] `hf-spark-x2.5-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2507.3 [低][検証] `hf-spark-x2.5-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2507.3.1 [低][テスト] `hf-spark-x2.5-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2507.3.2 [低][CI] `hf-spark-x2.5-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2508 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b`（Spark-X2.5 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.5-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2508.1 [低][カタログ] `hf-spark-x2.5-4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2508.1.1 [低][検証] `hf-spark-x2.5-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2508.1.2 [低][ライセンス] `hf-spark-x2.5-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2508.2 [低][カタログ] `hf-spark-x2.5-4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2508.2.1 [低][Python] `hf-spark-x2.5-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2508.2.2 [低][UI] `hf-spark-x2.5-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2508.3 [低][検証] `hf-spark-x2.5-4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2508.3.1 [低][テスト] `hf-spark-x2.5-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2508.3.2 [低][CI] `hf-spark-x2.5-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2509 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-4b-thinking`（Spark-X2.6 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.6-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2509.1 [低][カタログ] `hf-spark-x2.6-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2509.1.1 [低][検証] `hf-spark-x2.6-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2509.1.2 [低][ライセンス] `hf-spark-x2.6-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2509.2 [低][カタログ] `hf-spark-x2.6-4b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2509.2.1 [低][Python] `hf-spark-x2.6-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2509.2.2 [低][UI] `hf-spark-x2.6-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2509.3 [低][検証] `hf-spark-x2.6-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2509.3.1 [低][テスト] `hf-spark-x2.6-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2509.3.2 [低][CI] `hf-spark-x2.6-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2510 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-4b`（Spark-X2.6 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.6-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2510.1 [低][カタログ] `hf-spark-x2.6-4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2510.1.1 [低][検証] `hf-spark-x2.6-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2510.1.2 [低][ライセンス] `hf-spark-x2.6-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2510.2 [低][カタログ] `hf-spark-x2.6-4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2510.2.1 [低][Python] `hf-spark-x2.6-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2510.2.2 [低][UI] `hf-spark-x2.6-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2510.3 [低][検証] `hf-spark-x2.6-4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2510.3.1 [低][テスト] `hf-spark-x2.6-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2510.3.2 [低][CI] `hf-spark-x2.6-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2511 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b-japanese`（Atemoya Spark-X2.5 4B Japanese）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.5-4b-japanese` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2511.1 [低][カタログ] `hf-spark-x2.5-4b-japanese` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2511.1.1 [低][検証] `hf-spark-x2.5-4b-japanese` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2511.1.2 [低][ライセンス] `hf-spark-x2.5-4b-japanese` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2511.2 [低][カタログ] `hf-spark-x2.5-4b-japanese` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2511.2.1 [低][Python] `hf-spark-x2.5-4b-japanese` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2511.2.2 [低][UI] `hf-spark-x2.5-4b-japanese` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2511.3 [低][検証] `hf-spark-x2.5-4b-japanese` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2511.3.1 [低][テスト] `hf-spark-x2.5-4b-japanese` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2511.3.2 [低][CI] `hf-spark-x2.5-4b-japanese` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2512 [低][カタログ][検証] カタログモデル `hf-qwen3.5-4b-thinking`（Alibaba Qwen3.5 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2512.1 [低][カタログ] `hf-qwen3.5-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2512.1.1 [低][検証] `hf-qwen3.5-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2512.1.2 [低][ライセンス] `hf-qwen3.5-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2512.2 [低][カタログ] `hf-qwen3.5-4b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2512.2.1 [低][Python] `hf-qwen3.5-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2512.2.2 [低][UI] `hf-qwen3.5-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2512.3 [低][検証] `hf-qwen3.5-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2512.3.1 [低][テスト] `hf-qwen3.5-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2512.3.2 [低][CI] `hf-qwen3.5-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2513 [低][カタログ][検証] カタログモデル `hf-qwen3.5-4b`（Alibaba Qwen3.5 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2513.1 [低][カタログ] `hf-qwen3.5-4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2513.1.1 [低][検証] `hf-qwen3.5-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2513.1.2 [低][ライセンス] `hf-qwen3.5-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2513.2 [低][カタログ] `hf-qwen3.5-4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2513.2.1 [低][Python] `hf-qwen3.5-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2513.2.2 [低][UI] `hf-qwen3.5-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2513.3 [低][検証] `hf-qwen3.5-4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2513.3.1 [低][テスト] `hf-qwen3.5-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2513.3.2 [低][CI] `hf-qwen3.5-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2514 [低][カタログ][検証] カタログモデル `hf-neohorse-1-4b-thinking`（TokenRhythm NeoHorse-1 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-neohorse-1-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2514.1 [低][カタログ] `hf-neohorse-1-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2514.1.1 [低][検証] `hf-neohorse-1-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2514.1.2 [低][ライセンス] `hf-neohorse-1-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2514.2 [低][カタログ] `hf-neohorse-1-4b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2514.2.1 [低][Python] `hf-neohorse-1-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2514.2.2 [低][UI] `hf-neohorse-1-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2514.3 [低][検証] `hf-neohorse-1-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2514.3.1 [低][テスト] `hf-neohorse-1-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2514.3.2 [低][CI] `hf-neohorse-1-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2515 [低][カタログ][検証] カタログモデル `hf-neohorse-1-4b`（TokenRhythm NeoHorse-1 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-neohorse-1-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2515.1 [低][カタログ] `hf-neohorse-1-4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2515.1.1 [低][検証] `hf-neohorse-1-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2515.1.2 [低][ライセンス] `hf-neohorse-1-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2515.2 [低][カタログ] `hf-neohorse-1-4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2515.2.1 [低][Python] `hf-neohorse-1-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2515.2.2 [低][UI] `hf-neohorse-1-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2515.3 [低][検証] `hf-neohorse-1-4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2515.3.1 [低][テスト] `hf-neohorse-1-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2515.3.2 [低][CI] `hf-neohorse-1-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2516 [低][カタログ][検証] カタログモデル `hf-agents-a1-4b-thinking`（Shanghai AI Lab Agents-A1 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-agents-a1-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2516.1 [低][カタログ] `hf-agents-a1-4b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2516.1.1 [低][検証] `hf-agents-a1-4b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2516.1.2 [低][ライセンス] `hf-agents-a1-4b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2516.2 [低][カタログ] `hf-agents-a1-4b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2516.2.1 [低][Python] `hf-agents-a1-4b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2516.2.2 [低][UI] `hf-agents-a1-4b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2516.3 [低][検証] `hf-agents-a1-4b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2516.3.1 [低][テスト] `hf-agents-a1-4b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2516.3.2 [低][CI] `hf-agents-a1-4b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2517 [低][カタログ][検証] カタログモデル `hf-agents-a1-4b`（Shanghai AI Lab Agents-A1 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-agents-a1-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2517.1 [低][カタログ] `hf-agents-a1-4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2517.1.1 [低][検証] `hf-agents-a1-4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2517.1.2 [低][ライセンス] `hf-agents-a1-4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2517.2 [低][カタログ] `hf-agents-a1-4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2517.2.1 [低][Python] `hf-agents-a1-4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2517.2.2 [低][UI] `hf-agents-a1-4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2517.3 [低][検証] `hf-agents-a1-4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2517.3.1 [低][テスト] `hf-agents-a1-4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2517.3.2 [低][CI] `hf-agents-a1-4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2518 [低][カタログ][検証] カタログモデル `hf-gemma-4-e4b`（Google Gemma 4 E4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-4-e4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2518.1 [低][カタログ] `hf-gemma-4-e4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2518.1.1 [低][検証] `hf-gemma-4-e4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2518.1.2 [低][ライセンス] `hf-gemma-4-e4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2518.2 [低][カタログ] `hf-gemma-4-e4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2518.2.1 [低][Python] `hf-gemma-4-e4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2518.2.2 [低][UI] `hf-gemma-4-e4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2518.3 [低][検証] `hf-gemma-4-e4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2518.3.1 [低][テスト] `hf-gemma-4-e4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2518.3.2 [低][CI] `hf-gemma-4-e4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2519 [低][カタログ][検証] カタログモデル `hf-llm-jp-4.1-8b-thinking`（llm-jp-4.1 8B thinking）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-4.1-8b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2519.1 [低][カタログ] `hf-llm-jp-4.1-8b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2519.1.1 [低][検証] `hf-llm-jp-4.1-8b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2519.1.2 [低][ライセンス] `hf-llm-jp-4.1-8b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2519.2 [低][カタログ] `hf-llm-jp-4.1-8b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2519.2.1 [低][Python] `hf-llm-jp-4.1-8b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2519.2.2 [低][UI] `hf-llm-jp-4.1-8b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2519.3 [低][検証] `hf-llm-jp-4.1-8b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2519.3.1 [低][テスト] `hf-llm-jp-4.1-8b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2519.3.2 [低][CI] `hf-llm-jp-4.1-8b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2520 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-8b`（PFN PLaMo 3 Translate 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-translate-8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2520.1 [低][カタログ] `hf-plamo-3-translate-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2520.1.1 [低][検証] `hf-plamo-3-translate-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2520.1.2 [低][ライセンス] `hf-plamo-3-translate-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2520.2 [低][カタログ] `hf-plamo-3-translate-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2520.2.1 [低][Python] `hf-plamo-3-translate-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2520.2.2 [低][UI] `hf-plamo-3-translate-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2520.3 [低][検証] `hf-plamo-3-translate-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2520.3.1 [低][テスト] `hf-plamo-3-translate-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2520.3.2 [低][CI] `hf-plamo-3-translate-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2521 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-2-27b-thinking`（Prism ML Ternary Bonsai 2 27B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ternary-bonsai-2-27b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2521.1 [低][カタログ] `hf-ternary-bonsai-2-27b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2521.1.1 [低][検証] `hf-ternary-bonsai-2-27b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2521.1.2 [低][ライセンス] `hf-ternary-bonsai-2-27b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2521.2 [低][カタログ] `hf-ternary-bonsai-2-27b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2521.2.1 [低][Python] `hf-ternary-bonsai-2-27b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2521.2.2 [低][UI] `hf-ternary-bonsai-2-27b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2521.3 [低][検証] `hf-ternary-bonsai-2-27b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2521.3.1 [低][テスト] `hf-ternary-bonsai-2-27b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2521.3.2 [低][CI] `hf-ternary-bonsai-2-27b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2522 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-2-27b`（Prism ML Ternary Bonsai 2 27B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ternary-bonsai-2-27b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2522.1 [低][カタログ] `hf-ternary-bonsai-2-27b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2522.1.1 [低][検証] `hf-ternary-bonsai-2-27b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2522.1.2 [低][ライセンス] `hf-ternary-bonsai-2-27b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2522.2 [低][カタログ] `hf-ternary-bonsai-2-27b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2522.2.1 [低][Python] `hf-ternary-bonsai-2-27b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2522.2.2 [低][UI] `hf-ternary-bonsai-2-27b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2522.3 [低][検証] `hf-ternary-bonsai-2-27b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2522.3.1 [低][テスト] `hf-ternary-bonsai-2-27b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2522.3.2 [低][CI] `hf-ternary-bonsai-2-27b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2523 [低][カタログ][検証] カタログモデル `hf-youri-7b-chat`（rinna youri 7B chat）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-youri-7b-chat` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

#### T2523.1 [低][カタログ] `hf-youri-7b-chat` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2523.1.1 [低][検証] `hf-youri-7b-chat` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2523.1.2 [低][ライセンス] `hf-youri-7b-chat` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2523.2 [低][カタログ] `hf-youri-7b-chat` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2523.2.1 [低][Python] `hf-youri-7b-chat` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2523.2.2 [低][UI] `hf-youri-7b-chat` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2523.3 [低][検証] `hf-youri-7b-chat` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2523.3.1 [低][テスト] `hf-youri-7b-chat` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2523.3.2 [低][CI] `hf-youri-7b-chat` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2524 [低][カタログ][検証] カタログモデル `hf-elyza-japanese-llama-2-7b-instruct` / `hf-elyza-japanese-llama-2-7b-fast-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2524.1 [低][カタログ] `hf-elyza-japanese-llama-2-7b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2524.1.1 [低][検証] `hf-elyza-japanese-llama-2-7b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2524.1.2 [低][ライセンス] `hf-elyza-japanese-llama-2-7b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2524.2 [低][カタログ] `hf-elyza-japanese-llama-2-7b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2524.2.1 [低][Python] `hf-elyza-japanese-llama-2-7b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2524.2.2 [低][UI] `hf-elyza-japanese-llama-2-7b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2524.3 [低][検証] `hf-elyza-japanese-llama-2-7b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2524.3.1 [低][テスト] `hf-elyza-japanese-llama-2-7b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2524.3.2 [低][CI] `hf-elyza-japanese-llama-2-7b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2525 [低][カタログ][検証] カタログモデル `hf-calm2-7b-chat` / `hf-underdog-saluki-27b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2525.1 [低][カタログ] `hf-calm2-7b-chat` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2525.1.1 [低][検証] `hf-calm2-7b-chat` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2525.1.2 [低][ライセンス] `hf-calm2-7b-chat` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2525.2 [低][カタログ] `hf-calm2-7b-chat` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2525.2.1 [低][Python] `hf-calm2-7b-chat` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2525.2.2 [低][UI] `hf-calm2-7b-chat` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2525.3 [低][検証] `hf-calm2-7b-chat` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2525.3.1 [低][テスト] `hf-calm2-7b-chat` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2525.3.2 [低][CI] `hf-calm2-7b-chat` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2526 [低][カタログ][検証] カタログモデル `hf-underdog-saluki-27b` / `hf-evollm-jp-a-v1-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2526.1 [低][カタログ] `hf-underdog-saluki-27b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2526.1.1 [低][検証] `hf-underdog-saluki-27b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2526.1.2 [低][ライセンス] `hf-underdog-saluki-27b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2526.2 [低][カタログ] `hf-underdog-saluki-27b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2526.2.1 [低][Python] `hf-underdog-saluki-27b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2526.2.2 [低][UI] `hf-underdog-saluki-27b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2526.3 [低][検証] `hf-underdog-saluki-27b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2526.3.1 [低][テスト] `hf-underdog-saluki-27b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2526.3.2 [低][CI] `hf-underdog-saluki-27b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2527 [低][カタログ][検証] カタログモデル `hf-evollm-jp-v1-7b` / `hf-arrowpro-7b-kujira` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2527.1 [低][カタログ] `hf-evollm-jp-v1-7b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2527.1.1 [低][検証] `hf-evollm-jp-v1-7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2527.1.2 [低][ライセンス] `hf-evollm-jp-v1-7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2527.2 [低][カタログ] `hf-evollm-jp-v1-7b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2527.2.1 [低][Python] `hf-evollm-jp-v1-7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2527.2.2 [低][UI] `hf-evollm-jp-v1-7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2527.3 [低][検証] `hf-evollm-jp-v1-7b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2527.3.1 [低][テスト] `hf-evollm-jp-v1-7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2527.3.2 [低][CI] `hf-evollm-jp-v1-7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2528 [低][カタログ][検証] カタログモデル `hf-vecteus-v1` / `hf-umievo-gleipnir-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2528.1 [低][カタログ] `hf-vecteus-v1` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2528.1.1 [低][検証] `hf-vecteus-v1` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2528.1.2 [低][ライセンス] `hf-vecteus-v1` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2528.2 [低][カタログ] `hf-vecteus-v1` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2528.2.1 [低][Python] `hf-vecteus-v1` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2528.2.2 [低][UI] `hf-vecteus-v1` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2528.3 [低][検証] `hf-vecteus-v1` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2528.3.1 [低][テスト] `hf-vecteus-v1` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2528.3.2 [低][CI] `hf-vecteus-v1` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2529 [低][カタログ][検証] カタログモデル `hf-japanese-stablelm-instruct-gamma-7b` / `hf-japanese-stablelm-base-gamma-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2529.1 [低][カタログ] `hf-japanese-stablelm-instruct-gamma-7b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2529.1.1 [低][検証] `hf-japanese-stablelm-instruct-gamma-7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2529.1.2 [低][ライセンス] `hf-japanese-stablelm-instruct-gamma-7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2529.2 [低][カタログ] `hf-japanese-stablelm-instruct-gamma-7b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2529.2.1 [低][Python] `hf-japanese-stablelm-instruct-gamma-7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2529.2.2 [低][UI] `hf-japanese-stablelm-instruct-gamma-7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2529.3 [低][検証] `hf-japanese-stablelm-instruct-gamma-7b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2529.3.1 [低][テスト] `hf-japanese-stablelm-instruct-gamma-7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2529.3.2 [低][CI] `hf-japanese-stablelm-instruct-gamma-7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2530 [低][カタログ][検証] カタログモデル `hf-sarashina2-7b` / `hf-llm-jp-3-7.2b-instruct3` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2530.1 [低][カタログ] `hf-sarashina2-7b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2530.1.1 [低][検証] `hf-sarashina2-7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2530.1.2 [低][ライセンス] `hf-sarashina2-7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2530.2 [低][カタログ] `hf-sarashina2-7b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2530.2.1 [低][Python] `hf-sarashina2-7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2530.2.2 [低][UI] `hf-sarashina2-7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2530.3 [低][検証] `hf-sarashina2-7b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2530.3.1 [低][テスト] `hf-sarashina2-7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2530.3.2 [低][CI] `hf-sarashina2-7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2531 [低][カタログ][検証] カタログモデル `hf-oumuamua-7b-instruct-v2` / `hf-swallow-ms-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2531.1 [低][カタログ] `hf-oumuamua-7b-instruct-v2` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2531.1.1 [低][検証] `hf-oumuamua-7b-instruct-v2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2531.1.2 [低][ライセンス] `hf-oumuamua-7b-instruct-v2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2531.2 [低][カタログ] `hf-oumuamua-7b-instruct-v2` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2531.2.1 [低][Python] `hf-oumuamua-7b-instruct-v2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2531.2.2 [低][UI] `hf-oumuamua-7b-instruct-v2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2531.3 [低][検証] `hf-oumuamua-7b-instruct-v2` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2531.3.1 [低][テスト] `hf-oumuamua-7b-instruct-v2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2531.3.2 [低][CI] `hf-oumuamua-7b-instruct-v2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2532 [低][カタログ][検証] カタログモデル `hf-rakutenai-7b-chat` / `hf-rakutenai-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2532.1 [低][カタログ] `hf-rakutenai-7b-chat` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2532.1.1 [低][検証] `hf-rakutenai-7b-chat` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2532.1.2 [低][ライセンス] `hf-rakutenai-7b-chat` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2532.2 [低][カタログ] `hf-rakutenai-7b-chat` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2532.2.1 [低][Python] `hf-rakutenai-7b-chat` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2532.2.2 [低][UI] `hf-rakutenai-7b-chat` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2532.3 [低][検証] `hf-rakutenai-7b-chat` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2532.3.1 [低][テスト] `hf-rakutenai-7b-chat` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2532.3.2 [低][CI] `hf-rakutenai-7b-chat` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2533 [低][カタログ][検証] カタログモデル `hf-rakutenai-7b` / `hf-cat-translate-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2533.1 [低][カタログ] `hf-rakutenai-7b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2533.1.1 [低][検証] `hf-rakutenai-7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2533.1.2 [低][ライセンス] `hf-rakutenai-7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2533.2 [低][カタログ] `hf-rakutenai-7b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2533.2.1 [低][Python] `hf-rakutenai-7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2533.2.2 [低][UI] `hf-rakutenai-7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2533.3 [低][検証] `hf-rakutenai-7b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2533.3.1 [低][テスト] `hf-rakutenai-7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2533.3.2 [低][CI] `hf-rakutenai-7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2534 [低][カタログ][検証] カタログモデル `hf-tanuki-8b-dpo-v1.0` / `hf-qwen2.5-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2534.1 [低][カタログ] `hf-tanuki-8b-dpo-v1.0` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2534.1.1 [低][検証] `hf-tanuki-8b-dpo-v1.0` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2534.1.2 [低][ライセンス] `hf-tanuki-8b-dpo-v1.0` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2534.2 [低][カタログ] `hf-tanuki-8b-dpo-v1.0` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2534.2.1 [低][Python] `hf-tanuki-8b-dpo-v1.0` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2534.2.2 [低][UI] `hf-tanuki-8b-dpo-v1.0` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2534.3 [低][検証] `hf-tanuki-8b-dpo-v1.0` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2534.3.1 [低][テスト] `hf-tanuki-8b-dpo-v1.0` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2534.3.2 [低][CI] `hf-tanuki-8b-dpo-v1.0` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2535 [低][カタログ][検証] カタログモデル `hf-elyza-shortcut-1.0-qwen-7b` / `hf-deepseek-r1-qwen-7b-japanese` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2535.1 [低][カタログ] `hf-elyza-shortcut-1.0-qwen-7b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2535.1.1 [低][検証] `hf-elyza-shortcut-1.0-qwen-7b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2535.1.2 [低][ライセンス] `hf-elyza-shortcut-1.0-qwen-7b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2535.2 [低][カタログ] `hf-elyza-shortcut-1.0-qwen-7b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2535.2.1 [低][Python] `hf-elyza-shortcut-1.0-qwen-7b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2535.2.2 [低][UI] `hf-elyza-shortcut-1.0-qwen-7b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2535.3 [低][検証] `hf-elyza-shortcut-1.0-qwen-7b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2535.3.1 [低][テスト] `hf-elyza-shortcut-1.0-qwen-7b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2535.3.2 [低][CI] `hf-elyza-shortcut-1.0-qwen-7b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2536 [低][カタログ][検証] カタログモデル `hf-abeja-qwen2.5-7b-japanese` / `hf-llama-3-youko-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2536.1 [低][カタログ] `hf-abeja-qwen2.5-7b-japanese` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2536.1.1 [低][検証] `hf-abeja-qwen2.5-7b-japanese` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2536.1.2 [低][ライセンス] `hf-abeja-qwen2.5-7b-japanese` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2536.2 [低][カタログ] `hf-abeja-qwen2.5-7b-japanese` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2536.2.1 [低][Python] `hf-abeja-qwen2.5-7b-japanese` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2536.2.2 [低][UI] `hf-abeja-qwen2.5-7b-japanese` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2536.3 [低][検証] `hf-abeja-qwen2.5-7b-japanese` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2536.3.1 [低][テスト] `hf-abeja-qwen2.5-7b-japanese` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2536.3.2 [低][CI] `hf-abeja-qwen2.5-7b-japanese` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2537 [低][カタログ][検証] カタログモデル `hf-llama-3-youko-8b` / `hf-arrowcanaria-llama-8b-rl` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2537.1 [低][カタログ] `hf-llama-3-youko-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2537.1.1 [低][検証] `hf-llama-3-youko-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2537.1.2 [低][ライセンス] `hf-llama-3-youko-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2537.2 [低][カタログ] `hf-llama-3-youko-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2537.2.1 [低][Python] `hf-llama-3-youko-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2537.2.2 [低][UI] `hf-llama-3-youko-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2537.3 [低][検証] `hf-llama-3-youko-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2537.3.1 [低][テスト] `hf-llama-3-youko-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2537.3.2 [低][CI] `hf-llama-3-youko-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2538 [低][カタログ][検証] カタログモデル `hf-llama-3-karamaru-v1` / `hf-llama-3.1-swallow-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2538.1 [低][カタログ] `hf-llama-3-karamaru-v1` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2538.1.1 [低][検証] `hf-llama-3-karamaru-v1` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2538.1.2 [低][ライセンス] `hf-llama-3-karamaru-v1` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2538.2 [低][カタログ] `hf-llama-3-karamaru-v1` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2538.2.1 [低][Python] `hf-llama-3-karamaru-v1` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2538.2.2 [低][UI] `hf-llama-3-karamaru-v1` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2538.3 [低][検証] `hf-llama-3-karamaru-v1` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2538.3.1 [低][テスト] `hf-llama-3-karamaru-v1` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2538.3.2 [低][CI] `hf-llama-3-karamaru-v1` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2539 [低][カタログ][検証] カタログモデル `hf-llama-3-elyza-jp-8b` / `hf-plamo-3-nict-8b-base` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2539.1 [低][カタログ] `hf-llama-3-elyza-jp-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2539.1.1 [低][検証] `hf-llama-3-elyza-jp-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2539.1.2 [低][ライセンス] `hf-llama-3-elyza-jp-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2539.2 [低][カタログ] `hf-llama-3-elyza-jp-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2539.2.1 [低][Python] `hf-llama-3-elyza-jp-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2539.2.2 [低][UI] `hf-llama-3-elyza-jp-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2539.3 [低][検証] `hf-llama-3-elyza-jp-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2539.3.1 [低][テスト] `hf-llama-3-elyza-jp-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2539.3.2 [低][CI] `hf-llama-3-elyza-jp-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2540 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-qwen3-8b` / `hf-qwen3-ezo-8b-beta-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2540.1 [低][カタログ] `hf-shisa-v2.1-qwen3-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2540.1.1 [低][検証] `hf-shisa-v2.1-qwen3-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2540.1.2 [低][ライセンス] `hf-shisa-v2.1-qwen3-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2540.2 [低][カタログ] `hf-shisa-v2.1-qwen3-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2540.2.1 [低][Python] `hf-shisa-v2.1-qwen3-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2540.2.2 [低][UI] `hf-shisa-v2.1-qwen3-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2540.3 [低][検証] `hf-shisa-v2.1-qwen3-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2540.3.1 [低][テスト] `hf-shisa-v2.1-qwen3-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2540.3.2 [低][CI] `hf-shisa-v2.1-qwen3-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2541 [低][カタログ][検証] カタログモデル `hf-qwen3-ezo-8b-beta` / `hf-qwen3-8b-rp-v0.1` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2541.1 [低][カタログ] `hf-qwen3-ezo-8b-beta` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2541.1.1 [低][検証] `hf-qwen3-ezo-8b-beta` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2541.1.2 [低][ライセンス] `hf-qwen3-ezo-8b-beta` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2541.2 [低][カタログ] `hf-qwen3-ezo-8b-beta` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2541.2.1 [低][Python] `hf-qwen3-ezo-8b-beta` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2541.2.2 [低][UI] `hf-qwen3-ezo-8b-beta` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2541.3 [低][検証] `hf-qwen3-ezo-8b-beta` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2541.3.1 [低][テスト] `hf-qwen3-ezo-8b-beta` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2541.3.2 [低][CI] `hf-qwen3-ezo-8b-beta` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2542 [低][カタログ][検証] カタログモデル `hf-cat-thinking-8b` / `hf-qwen3-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2542.1 [低][カタログ] `hf-cat-thinking-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2542.1.1 [低][検証] `hf-cat-thinking-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2542.1.2 [低][ライセンス] `hf-cat-thinking-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2542.2 [低][カタログ] `hf-cat-thinking-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2542.2.1 [低][Python] `hf-cat-thinking-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2542.2.2 [低][UI] `hf-cat-thinking-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2542.3 [低][検証] `hf-cat-thinking-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2542.3.1 [低][テスト] `hf-cat-thinking-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2542.3.2 [低][CI] `hf-cat-thinking-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2543 [低][カタログ][検証] カタログモデル `hf-qwen3-8b` / `hf-qwen3-swallow-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2543.1 [低][カタログ] `hf-qwen3-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2543.1.1 [低][検証] `hf-qwen3-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2543.1.2 [低][ライセンス] `hf-qwen3-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2543.2 [低][カタログ] `hf-qwen3-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2543.2.1 [低][Python] `hf-qwen3-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2543.2.2 [低][UI] `hf-qwen3-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2543.3 [低][検証] `hf-qwen3-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2543.3.1 [低][テスト] `hf-qwen3-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2543.3.2 [低][CI] `hf-qwen3-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2544 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b` / `hf-qwen3-swallow-8b-sft-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2544.1 [低][カタログ] `hf-qwen3-swallow-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2544.1.1 [低][検証] `hf-qwen3-swallow-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2544.1.2 [低][ライセンス] `hf-qwen3-swallow-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2544.2 [低][カタログ] `hf-qwen3-swallow-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2544.2.1 [低][Python] `hf-qwen3-swallow-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2544.2.2 [低][UI] `hf-qwen3-swallow-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2544.3 [低][検証] `hf-qwen3-swallow-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2544.3.1 [低][テスト] `hf-qwen3-swallow-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2544.3.2 [低][CI] `hf-qwen3-swallow-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2545 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b-sft` / `hf-qwen3-swallow-8b-cpt-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2545.1 [低][カタログ] `hf-qwen3-swallow-8b-sft` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2545.1.1 [低][検証] `hf-qwen3-swallow-8b-sft` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2545.1.2 [低][ライセンス] `hf-qwen3-swallow-8b-sft` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2545.2 [低][カタログ] `hf-qwen3-swallow-8b-sft` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2545.2.1 [低][Python] `hf-qwen3-swallow-8b-sft` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2545.2.2 [低][UI] `hf-qwen3-swallow-8b-sft` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2545.3 [低][検証] `hf-qwen3-swallow-8b-sft` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2545.3.1 [低][テスト] `hf-qwen3-swallow-8b-sft` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2545.3.2 [低][CI] `hf-qwen3-swallow-8b-sft` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2546 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b-cpt` / `hf-medical-qwen3-swallow-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2546.1 [低][カタログ] `hf-qwen3-swallow-8b-cpt` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2546.1.1 [低][検証] `hf-qwen3-swallow-8b-cpt` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2546.1.2 [低][ライセンス] `hf-qwen3-swallow-8b-cpt` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2546.2 [低][カタログ] `hf-qwen3-swallow-8b-cpt` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2546.2.1 [低][Python] `hf-qwen3-swallow-8b-cpt` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2546.2.2 [低][UI] `hf-qwen3-swallow-8b-cpt` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2546.3 [低][検証] `hf-qwen3-swallow-8b-cpt` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2546.3.1 [低][テスト] `hf-qwen3-swallow-8b-cpt` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2546.3.2 [低][CI] `hf-qwen3-swallow-8b-cpt` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2547 [低][カタログ][検証] カタログモデル `hf-medical-qwen3-swallow-8b` / `hf-qwen3.5-27b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2547.1 [低][カタログ] `hf-medical-qwen3-swallow-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2547.1.1 [低][検証] `hf-medical-qwen3-swallow-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2547.1.2 [低][ライセンス] `hf-medical-qwen3-swallow-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2547.2 [低][カタログ] `hf-medical-qwen3-swallow-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2547.2.1 [低][Python] `hf-medical-qwen3-swallow-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2547.2.2 [低][UI] `hf-medical-qwen3-swallow-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2547.3 [低][検証] `hf-medical-qwen3-swallow-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2547.3.1 [低][テスト] `hf-medical-qwen3-swallow-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2547.3.2 [低][CI] `hf-medical-qwen3-swallow-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2548 [低][カタログ][検証] カタログモデル `hf-lumi-v2-llm-jp-4-8b` / `hf-llm-jp-4-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2548.1 [低][カタログ] `hf-lumi-v2-llm-jp-4-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2548.1.1 [低][検証] `hf-lumi-v2-llm-jp-4-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2548.1.2 [低][ライセンス] `hf-lumi-v2-llm-jp-4-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2548.2 [低][カタログ] `hf-lumi-v2-llm-jp-4-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2548.2.1 [低][Python] `hf-lumi-v2-llm-jp-4-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2548.2.2 [低][UI] `hf-lumi-v2-llm-jp-4-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2548.3 [低][検証] `hf-lumi-v2-llm-jp-4-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2548.3.1 [低][テスト] `hf-lumi-v2-llm-jp-4-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2548.3.2 [低][CI] `hf-lumi-v2-llm-jp-4-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2549 [低][カタログ][検証] カタログモデル `hf-llm-jp-4-8b-thinking` / `hf-granite-4.2-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2549.1 [低][カタログ] `hf-llm-jp-4-8b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2549.1.1 [低][検証] `hf-llm-jp-4-8b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2549.1.2 [低][ライセンス] `hf-llm-jp-4-8b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2549.2 [低][カタログ] `hf-llm-jp-4-8b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2549.2.1 [低][Python] `hf-llm-jp-4-8b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2549.2.2 [低][UI] `hf-llm-jp-4-8b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2549.3 [低][検証] `hf-llm-jp-4-8b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2549.3.1 [低][テスト] `hf-llm-jp-4-8b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2549.3.2 [低][CI] `hf-llm-jp-4-8b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2550 [低][カタログ][検証] カタログモデル `hf-granite-4.2-8b` / `hf-qwen3.5-9b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2550.1 [低][カタログ] `hf-granite-4.2-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2550.1.1 [低][検証] `hf-granite-4.2-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2550.1.2 [低][ライセンス] `hf-granite-4.2-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2550.2 [低][カタログ] `hf-granite-4.2-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2550.2.1 [低][Python] `hf-granite-4.2-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2550.2.2 [低][UI] `hf-granite-4.2-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2550.3 [低][検証] `hf-granite-4.2-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2550.3.1 [低][テスト] `hf-granite-4.2-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2550.3.2 [低][CI] `hf-granite-4.2-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2551 [低][カタログ][検証] カタログモデル `hf-qwen3.5-9b` / `hf-neohorse-1-9b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2551.1 [低][カタログ] `hf-qwen3.5-9b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2551.1.1 [低][検証] `hf-qwen3.5-9b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2551.1.2 [低][ライセンス] `hf-qwen3.5-9b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2551.2 [低][カタログ] `hf-qwen3.5-9b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2551.2.1 [低][Python] `hf-qwen3.5-9b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2551.2.2 [低][UI] `hf-qwen3.5-9b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2551.3 [低][検証] `hf-qwen3.5-9b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2551.3.1 [低][テスト] `hf-qwen3.5-9b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2551.3.2 [低][CI] `hf-qwen3.5-9b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2552 [低][カタログ][検証] カタログモデル `hf-neohorse-1-9b` / `hf-llm-jp-3.1-13b-instruct4` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2552.1 [低][カタログ] `hf-neohorse-1-9b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2552.1.1 [低][検証] `hf-neohorse-1-9b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2552.1.2 [低][ライセンス] `hf-neohorse-1-9b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2552.2 [低][カタログ] `hf-neohorse-1-9b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2552.2.1 [低][Python] `hf-neohorse-1-9b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2552.2.2 [低][UI] `hf-neohorse-1-9b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2552.3 [低][検証] `hf-neohorse-1-9b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2552.3.1 [低][テスト] `hf-neohorse-1-9b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2552.3.2 [低][CI] `hf-neohorse-1-9b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2553 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-unphi4-14b` / `hf-deepseek-r1-qwen-14b-japanese` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2553.1 [低][カタログ] `hf-shisa-v2.1-unphi4-14b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2553.1.1 [低][検証] `hf-shisa-v2.1-unphi4-14b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2553.1.2 [低][ライセンス] `hf-shisa-v2.1-unphi4-14b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2553.2 [低][カタログ] `hf-shisa-v2.1-unphi4-14b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2553.2.1 [低][Python] `hf-shisa-v2.1-unphi4-14b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2553.2.2 [低][UI] `hf-shisa-v2.1-unphi4-14b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2553.3 [低][検証] `hf-shisa-v2.1-unphi4-14b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2553.3.1 [低][テスト] `hf-shisa-v2.1-unphi4-14b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2553.3.2 [低][CI] `hf-shisa-v2.1-unphi4-14b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2554 [低][カタログ][検証] カタログモデル `hf-abeja-qwen3-14b-agentic-thinking` / `hf-abeja-qwen3-14b-agentic` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2554.1 [低][カタログ] `hf-abeja-qwen3-14b-agentic-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2554.1.1 [低][検証] `hf-abeja-qwen3-14b-agentic-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2554.1.2 [低][ライセンス] `hf-abeja-qwen3-14b-agentic-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2554.2 [低][カタログ] `hf-abeja-qwen3-14b-agentic-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2554.2.1 [低][Python] `hf-abeja-qwen3-14b-agentic-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2554.2.2 [低][UI] `hf-abeja-qwen3-14b-agentic-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2554.3 [低][検証] `hf-abeja-qwen3-14b-agentic-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2554.3.1 [低][テスト] `hf-abeja-qwen3-14b-agentic-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2554.3.2 [低][CI] `hf-abeja-qwen3-14b-agentic-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2555 [低][カタログ][検証] カタログモデル `hf-qwen3-14b-thinking` / `hf-qwen3-14b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2555.1 [低][カタログ] `hf-qwen3-14b-thinking` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2555.1.1 [低][検証] `hf-qwen3-14b-thinking` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2555.1.2 [低][ライセンス] `hf-qwen3-14b-thinking` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2555.2 [低][カタログ] `hf-qwen3-14b-thinking` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2555.2.1 [低][Python] `hf-qwen3-14b-thinking` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2555.2.2 [低][UI] `hf-qwen3-14b-thinking` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2555.3 [低][検証] `hf-qwen3-14b-thinking` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2555.3.1 [低][テスト] `hf-qwen3-14b-thinking` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2555.3.2 [低][CI] `hf-qwen3-14b-thinking` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2556 [低][カタログ][検証] カタログモデル `hf-gemma-3-27b-q2` / `hf-qwen3.5-35b-a3b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2556.1 [低][カタログ] `hf-gemma-3-27b-q2` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2556.1.1 [低][検証] `hf-gemma-3-27b-q2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2556.1.2 [低][ライセンス] `hf-gemma-3-27b-q2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2556.2 [低][カタログ] `hf-gemma-3-27b-q2` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2556.2.1 [低][Python] `hf-gemma-3-27b-q2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2556.2.2 [低][UI] `hf-gemma-3-27b-q2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2556.3 [低][検証] `hf-gemma-3-27b-q2` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2556.3.1 [低][テスト] `hf-gemma-3-27b-q2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2556.3.2 [低][CI] `hf-gemma-3-27b-q2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2557 [低][カタログ][検証] カタログモデル `hf-qwen3-30b-a3b-q2` / `hf-qwen4-35b-a3b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2557.1 [低][カタログ] `hf-qwen3-30b-a3b-q2` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2557.1.1 [低][検証] `hf-qwen3-30b-a3b-q2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2557.1.2 [低][ライセンス] `hf-qwen3-30b-a3b-q2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2557.2 [低][カタログ] `hf-qwen3-30b-a3b-q2` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2557.2.1 [低][Python] `hf-qwen3-30b-a3b-q2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2557.2.2 [低][UI] `hf-qwen3-30b-a3b-q2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2557.3 [低][検証] `hf-qwen3-30b-a3b-q2` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2557.3.1 [低][テスト] `hf-qwen3-30b-a3b-q2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2557.3.2 [低][CI] `hf-qwen3-30b-a3b-q2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2558 [低][カタログ][検証] カタログモデル `hf-gemma-3-12b` / `hf-qwen3-32b-q2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2558.1 [低][カタログ] `hf-gemma-3-12b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2558.1.1 [低][検証] `hf-gemma-3-12b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2558.1.2 [低][ライセンス] `hf-gemma-3-12b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2558.2 [低][カタログ] `hf-gemma-3-12b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2558.2.1 [低][Python] `hf-gemma-3-12b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2558.2.2 [低][UI] `hf-gemma-3-12b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2558.3 [低][検証] `hf-gemma-3-12b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2558.3.1 [低][テスト] `hf-gemma-3-12b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2558.3.2 [低][CI] `hf-gemma-3-12b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2559 [低][カタログ][検証] カタログモデル `hf-mistral-nemo-japanese-instruct-2408` / `hf-shisa-v2-mistral-nemo-12b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2559.1 [低][カタログ] `hf-mistral-nemo-japanese-instruct-2408` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2559.1.1 [低][検証] `hf-mistral-nemo-japanese-instruct-2408` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2559.1.2 [低][ライセンス] `hf-mistral-nemo-japanese-instruct-2408` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2559.2 [低][カタログ] `hf-mistral-nemo-japanese-instruct-2408` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2559.2.1 [低][Python] `hf-mistral-nemo-japanese-instruct-2408` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2559.2.2 [低][UI] `hf-mistral-nemo-japanese-instruct-2408` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2559.3 [低][検証] `hf-mistral-nemo-japanese-instruct-2408` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2559.3.1 [低][テスト] `hf-mistral-nemo-japanese-instruct-2408` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2559.3.2 [低][CI] `hf-mistral-nemo-japanese-instruct-2408` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2560 [低][カタログ][検証] カタログモデル `hf-pythia-14m` / `hf-pythia-70m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2560.1 [低][カタログ] `hf-pythia-14m` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2560.1.1 [低][検証] `hf-pythia-14m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2560.1.2 [低][ライセンス] `hf-pythia-14m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2560.2 [低][カタログ] `hf-pythia-14m` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2560.2.1 [低][Python] `hf-pythia-14m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2560.2.2 [低][UI] `hf-pythia-14m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2560.3 [低][検証] `hf-pythia-14m` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2560.3.1 [低][テスト] `hf-pythia-14m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2560.3.2 [低][CI] `hf-pythia-14m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2561 [低][カタログ][検証] カタログモデル `hf-distilgpt2` / `hf-gpt2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2561.1 [低][カタログ] `hf-distilgpt2` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2561.1.1 [低][検証] `hf-distilgpt2` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2561.1.2 [低][ライセンス] `hf-distilgpt2` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2561.2 [低][カタログ] `hf-distilgpt2` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2561.2.1 [低][Python] `hf-distilgpt2` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2561.2.2 [低][UI] `hf-distilgpt2` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2561.3 [低][検証] `hf-distilgpt2` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2561.3.1 [低][テスト] `hf-distilgpt2` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2561.3.2 [低][CI] `hf-distilgpt2` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2562 [低][カタログ][検証] カタログモデル `hf-smollm2-135m-instruct` / `hf-smollm2-135m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2562.1 [低][カタログ] `hf-smollm2-135m-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2562.1.1 [低][検証] `hf-smollm2-135m-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2562.1.2 [低][ライセンス] `hf-smollm2-135m-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2562.2 [低][カタログ] `hf-smollm2-135m-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2562.2.1 [低][Python] `hf-smollm2-135m-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2562.2.2 [低][UI] `hf-smollm2-135m-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2562.3 [低][検証] `hf-smollm2-135m-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2562.3.1 [低][テスト] `hf-smollm2-135m-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2562.3.2 [低][CI] `hf-smollm2-135m-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2563 [低][カタログ][検証] カタログモデル `hf-pythia-160m` / `hf-bonsai-1.7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2563.1 [低][カタログ] `hf-pythia-160m` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2563.1.1 [低][検証] `hf-pythia-160m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2563.1.2 [低][ライセンス] `hf-pythia-160m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2563.2 [低][カタログ] `hf-pythia-160m` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2563.2.1 [低][Python] `hf-pythia-160m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2563.2.2 [低][UI] `hf-pythia-160m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2563.3 [低][検証] `hf-pythia-160m` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2563.3.1 [低][テスト] `hf-pythia-160m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2563.3.2 [低][CI] `hf-pythia-160m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2564 [低][カタログ][検証] カタログモデル `hf-gpt2-medium` / `hf-smollm2-360m-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2564.1 [低][カタログ] `hf-gpt2-medium` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2564.1.1 [低][検証] `hf-gpt2-medium` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2564.1.2 [低][ライセンス] `hf-gpt2-medium` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2564.2 [低][カタログ] `hf-gpt2-medium` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2564.2.1 [低][Python] `hf-gpt2-medium` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2564.2.2 [低][UI] `hf-gpt2-medium` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2564.3 [低][検証] `hf-gpt2-medium` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2564.3.1 [低][テスト] `hf-gpt2-medium` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2564.3.2 [低][CI] `hf-gpt2-medium` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2565 [低][カタログ][検証] カタログモデル `hf-smollm2-360m` / `hf-pythia-410m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2565.1 [低][カタログ] `hf-smollm2-360m` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2565.1.1 [低][検証] `hf-smollm2-360m` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2565.1.2 [低][ライセンス] `hf-smollm2-360m` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2565.2 [低][カタログ] `hf-smollm2-360m` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2565.2.1 [低][Python] `hf-smollm2-360m` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2565.2.2 [低][UI] `hf-smollm2-360m` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2565.3 [低][検証] `hf-smollm2-360m` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2565.3.1 [低][テスト] `hf-smollm2-360m` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2565.3.2 [低][CI] `hf-smollm2-360m` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2566 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-0.5b-instruct` / `hf-gpt2-large` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2566.1 [低][カタログ] `hf-qwen2.5-coder-0.5b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2566.1.1 [低][検証] `hf-qwen2.5-coder-0.5b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2566.1.2 [低][ライセンス] `hf-qwen2.5-coder-0.5b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2566.2 [低][カタログ] `hf-qwen2.5-coder-0.5b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2566.2.1 [低][Python] `hf-qwen2.5-coder-0.5b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2566.2.2 [低][UI] `hf-qwen2.5-coder-0.5b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2566.3 [低][検証] `hf-qwen2.5-coder-0.5b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2566.3.1 [低][テスト] `hf-qwen2.5-coder-0.5b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2566.3.2 [低][CI] `hf-qwen2.5-coder-0.5b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2567 [低][カタログ][検証] カタログモデル `hf-bitnet-b1.58-2b-4t` / `hf-pythia-1b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2567.1 [低][カタログ] `hf-bitnet-b1.58-2b-4t` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2567.1.1 [低][検証] `hf-bitnet-b1.58-2b-4t` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2567.1.2 [低][ライセンス] `hf-bitnet-b1.58-2b-4t` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2567.2 [低][カタログ] `hf-bitnet-b1.58-2b-4t` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2567.2.1 [低][Python] `hf-bitnet-b1.58-2b-4t` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2567.2.2 [低][UI] `hf-bitnet-b1.58-2b-4t` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2567.3 [低][検証] `hf-bitnet-b1.58-2b-4t` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2567.3.1 [低][テスト] `hf-bitnet-b1.58-2b-4t` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2567.3.2 [低][CI] `hf-bitnet-b1.58-2b-4t` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2568 [低][カタログ][検証] カタログモデル `hf-tinyllama-1.1b-chat` / `hf-minicpm5-1b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2568.1 [低][カタログ] `hf-tinyllama-1.1b-chat` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2568.1.1 [低][検証] `hf-tinyllama-1.1b-chat` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2568.1.2 [低][ライセンス] `hf-tinyllama-1.1b-chat` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2568.2 [低][カタログ] `hf-tinyllama-1.1b-chat` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2568.2.1 [低][Python] `hf-tinyllama-1.1b-chat` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2568.2.2 [低][UI] `hf-tinyllama-1.1b-chat` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2568.3 [低][検証] `hf-tinyllama-1.1b-chat` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2568.3.1 [低][テスト] `hf-tinyllama-1.1b-chat` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2568.3.2 [低][CI] `hf-tinyllama-1.1b-chat` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2569 [低][カタログ][検証] カタログモデル `hf-minicpm5-1b` / `hf-llama-3.2-1b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2569.1 [低][カタログ] `hf-minicpm5-1b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2569.1.1 [低][検証] `hf-minicpm5-1b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2569.1.2 [低][ライセンス] `hf-minicpm5-1b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2569.2 [低][カタログ] `hf-minicpm5-1b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2569.2.1 [低][Python] `hf-minicpm5-1b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2569.2.2 [低][UI] `hf-minicpm5-1b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2569.3 [低][検証] `hf-minicpm5-1b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2569.3.1 [低][テスト] `hf-minicpm5-1b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2569.3.2 [低][CI] `hf-minicpm5-1b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2570 [低][カタログ][検証] カタログモデル `hf-pythia-1.4b` / `hf-qwen2.5-coder-1.5b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2570.1 [低][カタログ] `hf-pythia-1.4b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2570.1.1 [低][検証] `hf-pythia-1.4b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2570.1.2 [低][ライセンス] `hf-pythia-1.4b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2570.2 [低][カタログ] `hf-pythia-1.4b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2570.2.1 [低][Python] `hf-pythia-1.4b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2570.2.2 [低][UI] `hf-pythia-1.4b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2570.3 [低][検証] `hf-pythia-1.4b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2570.3.1 [低][テスト] `hf-pythia-1.4b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2570.3.2 [低][CI] `hf-pythia-1.4b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2571 [低][カタログ][検証] カタログモデル `hf-gpt2-xl` / `hf-smollm2-1.7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2571.1 [低][カタログ] `hf-gpt2-xl` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2571.1.1 [低][検証] `hf-gpt2-xl` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2571.1.2 [低][ライセンス] `hf-gpt2-xl` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2571.2 [低][カタログ] `hf-gpt2-xl` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2571.2.1 [低][Python] `hf-gpt2-xl` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2571.2.2 [低][UI] `hf-gpt2-xl` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2571.3 [低][検証] `hf-gpt2-xl` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2571.3.1 [低][テスト] `hf-gpt2-xl` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2571.3.2 [低][CI] `hf-gpt2-xl` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2572 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-qwen-1.5b` / `hf-minicpm5-2b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2572.1 [低][カタログ] `hf-deepseek-r1-qwen-1.5b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2572.1.1 [低][検証] `hf-deepseek-r1-qwen-1.5b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2572.1.2 [低][ライセンス] `hf-deepseek-r1-qwen-1.5b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2572.2 [低][カタログ] `hf-deepseek-r1-qwen-1.5b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2572.2.1 [低][Python] `hf-deepseek-r1-qwen-1.5b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2572.2.2 [低][UI] `hf-deepseek-r1-qwen-1.5b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2572.3 [低][検証] `hf-deepseek-r1-qwen-1.5b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2572.3.1 [低][テスト] `hf-deepseek-r1-qwen-1.5b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2572.3.2 [低][CI] `hf-deepseek-r1-qwen-1.5b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2573 [低][カタログ][検証] カタログモデル `hf-minicpm5-2b` / `hf-pythia-2.8b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2573.1 [低][カタログ] `hf-minicpm5-2b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2573.1.1 [低][検証] `hf-minicpm5-2b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2573.1.2 [低][ライセンス] `hf-minicpm5-2b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2573.2 [低][カタログ] `hf-minicpm5-2b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2573.2.1 [低][Python] `hf-minicpm5-2b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2573.2.2 [低][UI] `hf-minicpm5-2b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2573.3 [低][検証] `hf-minicpm5-2b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2573.3.1 [低][テスト] `hf-minicpm5-2b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2573.3.2 [低][CI] `hf-minicpm5-2b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2574 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-3b-instruct` / `hf-llama-3.2-3b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2574.1 [低][カタログ] `hf-qwen2.5-coder-3b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2574.1.1 [低][検証] `hf-qwen2.5-coder-3b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2574.1.2 [低][ライセンス] `hf-qwen2.5-coder-3b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2574.2 [低][カタログ] `hf-qwen2.5-coder-3b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2574.2.1 [低][Python] `hf-qwen2.5-coder-3b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2574.2.2 [低][UI] `hf-qwen2.5-coder-3b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2574.3 [低][検証] `hf-qwen2.5-coder-3b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2574.3.1 [低][テスト] `hf-qwen2.5-coder-3b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2574.3.2 [低][CI] `hf-qwen2.5-coder-3b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2575 [低][カタログ][検証] カタログモデル `hf-hermes-3-llama-3.2-3b` / `hf-phi-3-mini-4k-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2575.1 [低][カタログ] `hf-hermes-3-llama-3.2-3b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2575.1.1 [低][検証] `hf-hermes-3-llama-3.2-3b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2575.1.2 [低][ライセンス] `hf-hermes-3-llama-3.2-3b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2575.2 [低][カタログ] `hf-hermes-3-llama-3.2-3b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2575.2.1 [低][Python] `hf-hermes-3-llama-3.2-3b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2575.2.2 [低][UI] `hf-hermes-3-llama-3.2-3b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2575.3 [低][検証] `hf-hermes-3-llama-3.2-3b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2575.3.1 [低][テスト] `hf-hermes-3-llama-3.2-3b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2575.3.2 [低][CI] `hf-hermes-3-llama-3.2-3b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2576 [低][カタログ][検証] カタログモデル `hf-pythia-6.9b` / `hf-mistral-7b-instruct-v0.2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2576.1 [低][カタログ] `hf-pythia-6.9b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2576.1.1 [低][検証] `hf-pythia-6.9b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2576.1.2 [低][ライセンス] `hf-pythia-6.9b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2576.2 [低][カタログ] `hf-pythia-6.9b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2576.2.1 [低][Python] `hf-pythia-6.9b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2576.2.2 [低][UI] `hf-pythia-6.9b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2576.3 [低][検証] `hf-pythia-6.9b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2576.3.1 [低][テスト] `hf-pythia-6.9b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2576.3.2 [低][CI] `hf-pythia-6.9b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2577 [低][カタログ][検証] カタログモデル `hf-zephyr-7b-beta` / `hf-mistral-7b-instruct-v0.3` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2577.1 [低][カタログ] `hf-zephyr-7b-beta` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2577.1.1 [低][検証] `hf-zephyr-7b-beta` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2577.1.2 [低][ライセンス] `hf-zephyr-7b-beta` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2577.2 [低][カタログ] `hf-zephyr-7b-beta` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2577.2.1 [低][Python] `hf-zephyr-7b-beta` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2577.2.2 [低][UI] `hf-zephyr-7b-beta` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2577.3 [低][検証] `hf-zephyr-7b-beta` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2577.3.1 [低][テスト] `hf-zephyr-7b-beta` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2577.3.2 [低][CI] `hf-zephyr-7b-beta` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2578 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-7b-instruct` / `hf-deepseek-r1-qwen-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2578.1 [低][カタログ] `hf-qwen2.5-coder-7b-instruct` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2578.1.1 [低][検証] `hf-qwen2.5-coder-7b-instruct` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2578.1.2 [低][ライセンス] `hf-qwen2.5-coder-7b-instruct` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2578.2 [低][カタログ] `hf-qwen2.5-coder-7b-instruct` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2578.2.1 [低][Python] `hf-qwen2.5-coder-7b-instruct` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2578.2.2 [低][UI] `hf-qwen2.5-coder-7b-instruct` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2578.3 [低][検証] `hf-qwen2.5-coder-7b-instruct` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2578.3.1 [低][テスト] `hf-qwen2.5-coder-7b-instruct` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2578.3.2 [低][CI] `hf-qwen2.5-coder-7b-instruct` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2579 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-llama-8b` / `hf-llama-3.1-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2579.1 [低][カタログ] `hf-deepseek-r1-llama-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2579.1.1 [低][検証] `hf-deepseek-r1-llama-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2579.1.2 [低][ライセンス] `hf-deepseek-r1-llama-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2579.2 [低][カタログ] `hf-deepseek-r1-llama-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2579.2.1 [低][Python] `hf-deepseek-r1-llama-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2579.2.2 [低][UI] `hf-deepseek-r1-llama-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2579.3 [低][検証] `hf-deepseek-r1-llama-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2579.3.1 [低][テスト] `hf-deepseek-r1-llama-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2579.3.2 [低][CI] `hf-deepseek-r1-llama-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2580 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-0528-qwen3-8b` / `hf-gpt-oss-20b-q4` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

#### T2580.1 [低][カタログ] `hf-deepseek-r1-0528-qwen3-8b` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2580.1.1 [低][検証] `hf-deepseek-r1-0528-qwen3-8b` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2580.1.2 [低][ライセンス] `hf-deepseek-r1-0528-qwen3-8b` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2580.2 [低][カタログ] `hf-deepseek-r1-0528-qwen3-8b` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2580.2.1 [低][Python] `hf-deepseek-r1-0528-qwen3-8b` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2580.2.2 [低][UI] `hf-deepseek-r1-0528-qwen3-8b` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2580.3 [低][検証] `hf-deepseek-r1-0528-qwen3-8b` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2580.3.1 [低][テスト] `hf-deepseek-r1-0528-qwen3-8b` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2580.3.2 [低][CI] `hf-deepseek-r1-0528-qwen3-8b` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2592 [低][カタログ][UI] モデル詳細カード（`ModelDetails.tsx`）でのライセンス全文リンク・パラメータ数・量子化ビット幅・対応機能バッジ表示整理 — 状態: **未着手**
- 背景: 透明性と選択しやすさを高める。

#### T2592.1 [低][UI] `ModelDetails.tsx` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2592.1.1 [低][モバイル] `ModelDetails.tsx` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2592.1.2 [低][a11y] `ModelDetails.tsx` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2592.2 [低][UI] `ModelDetails.tsx` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2592.2.1 [低][実装] `ModelDetails.tsx` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2592.2.2 [低][i18n] `ModelDetails.tsx` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2592.3 [低][検証] `ModelDetails.tsx` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2592.3.1 [低][テスト] `ModelDetails.tsx` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2592.3.2 [低][ブラウザ] `ModelDetails.tsx` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2593 [低][カタログ][Python] カスタムモデル URL 登録（ユーザー任意 HF / GGUF 追加）のバリデーション・ローカル保存・削除フロー検証 — 状態: **未着手**
- 背景: カタログ外モデルの試験導入を安全にする。

#### T2593.1 [低][カタログ] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2593.1.1 [低][検証] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2593.1.2 [低][ライセンス] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2593.2 [低][カタログ] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2593.2.1 [低][Python] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2593.2.2 [低][UI] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2593.3 [低][検証] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2593.3.1 [低][テスト] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2593.3.2 [低][CI] 「### T2593 [低][カタログ][Python] カスタムモデル URL…」 の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード時）の取得速度・応答品質・モバイル安全性の定期見直し基準策定 — 状態: **未着手**
- 背景: 最も多くの訪問者が触れる既定モデルの品質を保つ。

#### T2594.1 [低][カタログ] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2594.1.1 [低][検証] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2594.1.2 [低][ライセンス] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2594.2 [低][カタログ] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2594.2.1 [低][Python] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2594.2.2 [低][UI] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2594.3 [低][検証] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2594.3.1 [低][テスト] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2594.3.2 [低][CI] 「### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード…」 の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2595 [低][カタログ][性能] `catalog/generated/index.json` のキー短縮・不要フィールド分離による転送サイズ 30% 削減検討 — 状態: **未着手**
- 背景: 初期ロード高速化へ寄与する。

#### T2595.1 [低][カタログ] `catalog/generated/index.json` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2595.1.1 [低][検証] `catalog/generated/index.json` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2595.1.2 [低][ライセンス] `catalog/generated/index.json` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2595.2 [低][カタログ] `catalog/generated/index.json` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2595.2.1 [低][Python] `catalog/generated/index.json` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2595.2.2 [低][UI] `catalog/generated/index.json` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2595.3 [低][検証] `catalog/generated/index.json` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2595.3.1 [低][テスト] `catalog/generated/index.json` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2595.3.2 [低][CI] `catalog/generated/index.json` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2596 [低][カタログ][検証] モデル別既定 `prompt` / `placeholder` の日英ローカライズ整合性と自然さ点検 — 状態: **未着手**
- 背景: UI 言語に応じた違和感のない初期表示を保つ。

#### T2596.1 [低][カタログ] `prompt` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2596.1.1 [低][検証] `prompt` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2596.1.2 [低][ライセンス] `prompt` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2596.2 [低][カタログ] `prompt` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2596.2.1 [低][Python] `prompt` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2596.2.2 [低][UI] `prompt` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2596.3 [低][検証] `prompt` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2596.3.1 [低][テスト] `prompt` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2596.3.2 [低][CI] `prompt` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2597 [低][カタログ][検証] Speculative Decoding 推奨ドラフトペア定義の語彙一致・トークナイザ互換自動検証 — 状態: **未着手**
- 背景: ドラフト組合せ不整合による失敗を防ぐ。

#### T2597.1 [低][カタログ] 「### T2597 [低][カタログ][検証] Speculative Deco…」 のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2597.1.1 [低][検証] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2597.1.2 [低][ライセンス] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2597.2 [低][カタログ] 「### T2597 [低][カタログ][検証] Speculative Deco…」 のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2597.2.1 [低][Python] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2597.2.2 [低][UI] 「### T2597 [低][カタログ][検証] Speculative Deco…」 のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2597.3 [低][検証] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2597.3.1 [低][テスト] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2597.3.2 [低][CI] 「### T2597 [低][カタログ][検証] Speculative Deco…」 の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apache-2.0 / MIT / Gemma / Llama Community 等）のバッジ分類正確性監査 — 状態: **未着手**
- 背景: ライセンス誤表示リスクを排除する。

#### T2598.1 [低][カタログ] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2598.1.1 [低][検証] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2598.1.2 [低][ライセンス] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2598.2 [低][カタログ] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2598.2.1 [低][Python] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2598.2.2 [低][UI] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2598.3 [低][検証] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2598.3.1 [低][テスト] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2598.3.2 [低][CI] 「### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apa…」 の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレート・自動検証チェックリスト（変換・PPL・ライセンス・サイズ）整備 — 状態: **未着手**
- 背景: カタログ拡張時の品質を一定に保つ。

#### T2599.1 [低][カタログ] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2599.1.1 [低][検証] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2599.1.2 [低][ライセンス] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2599.2 [低][カタログ] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2599.2.1 [低][Python] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2599.2.2 [低][UI] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2599.3 [低][検証] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2599.3.1 [低][テスト] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2599.3.2 [低][CI] 「### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレ…」 の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2600 [低][カタログ][ドキュメント] `docs/notes/adding/models-list.md` を最新の `catalog/schema.json` と Python 検証ツール手順へ同期 — 状態: **未着手**
- 背景: カタログ保守ドキュメントの陳腐化を防ぐ。

#### T2600.1 [低][カタログ] `docs/notes/adding/models-list.md` のメタデータ・URL・ライセンス実態監査 — 状態: **未着手**
##### T2600.1.1 [低][検証] `docs/notes/adding/models-list.md` の `catalog/models.json` スキーマ・`bytes`・取得 URL 生存（HTTP 200/LFS）確認 — 状態: **未着手**
##### T2600.1.2 [低][ライセンス] `docs/notes/adding/models-list.md` の `src/models/licenses.ts` 帰属表記・テンプレート・量子化指定整合確認 — 状態: **未着手**

#### T2600.2 [低][カタログ] `docs/notes/adding/models-list.md` のカタログ定義修正と生成物再ビルド — 状態: **未着手**
##### T2600.2.1 [低][Python] `docs/notes/adding/models-list.md` の不足メタデータ補完・推奨端末分類更新および `build_catalog_split.py` 実行 — 状態: **未着手**
##### T2600.2.2 [低][UI] `docs/notes/adding/models-list.md` のピッカー表示・検索フィルタ・端末収容判定整合確認 — 状態: **未着手**

#### T2600.3 [低][検証] `docs/notes/adding/models-list.md` の自動検証ゲート・リンクチェック通過確認 — 状態: **未着手**
##### T2600.3.1 [低][テスト] `docs/notes/adding/models-list.md` の `verify_catalog.py` / `check_hf_links.py` 通過確認 — 状態: **未着手**
##### T2600.3.2 [低][CI] `docs/notes/adding/models-list.md` の `catalog-links.yml` および `dist-check.ts` 通過確認 — 状態: **未着手**

### T2601 [低][ツール][スクリプト] `scripts/build_benchmark_tables.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_benchmark_tables.py`（27行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2601.1 [低][CI] `scripts/build_benchmark_tables.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2601.1.1 [低][分析] `scripts/build_benchmark_tables.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2601.1.2 [低][設計] `scripts/build_benchmark_tables.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2601.2 [低][実装] `scripts/build_benchmark_tables.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2601.2.1 [低][実装] `scripts/build_benchmark_tables.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2601.2.2 [低][検証] `scripts/build_benchmark_tables.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2601.3 [低][CI] `scripts/build_benchmark_tables.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2601.3.1 [低][CI] `scripts/build_benchmark_tables.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2601.3.2 [低][記録] `scripts/build_benchmark_tables.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2604 [低][ツール][スクリプト] `scripts/build_models_facts.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_models_facts.py`（57行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2604.1 [低][CI] `scripts/build_models_facts.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2604.1.1 [低][分析] `scripts/build_models_facts.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2604.1.2 [低][設計] `scripts/build_models_facts.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2604.2 [低][実装] `scripts/build_models_facts.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2604.2.1 [低][実装] `scripts/build_models_facts.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2604.2.2 [低][検証] `scripts/build_models_facts.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2604.3 [低][CI] `scripts/build_models_facts.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2604.3.1 [低][CI] `scripts/build_models_facts.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2604.3.2 [低][記録] `scripts/build_models_facts.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2605 [低][ツール][スクリプト] `scripts/build_ui_static.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_ui_static.py`（57行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2605.1 [低][CI] `scripts/build_ui_static.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2605.1.1 [低][分析] `scripts/build_ui_static.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2605.1.2 [低][設計] `scripts/build_ui_static.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2605.2 [低][実装] `scripts/build_ui_static.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2605.2.1 [低][実装] `scripts/build_ui_static.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2605.2.2 [低][検証] `scripts/build_ui_static.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2605.3 [低][CI] `scripts/build_ui_static.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2605.3.1 [低][CI] `scripts/build_ui_static.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2605.3.2 [低][記録] `scripts/build_ui_static.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2606 [低][ツール][スクリプト] `scripts/build_wgsl.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_wgsl.py`（86行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2606.1 [低][CI] `scripts/build_wgsl.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2606.1.1 [低][分析] `scripts/build_wgsl.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2606.1.2 [低][設計] `scripts/build_wgsl.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2606.2 [低][実装] `scripts/build_wgsl.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2606.2.1 [低][実装] `scripts/build_wgsl.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2606.2.2 [低][検証] `scripts/build_wgsl.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2606.3 [低][CI] `scripts/build_wgsl.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2606.3.1 [低][CI] `scripts/build_wgsl.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2606.3.2 [低][記録] `scripts/build_wgsl.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2607 [低][ツール][スクリプト] `scripts/build_wgsl.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_wgsl.ts`（71行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2607.1 [低][CI] `scripts/build_wgsl.ts` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2607.1.1 [低][分析] `scripts/build_wgsl.ts` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2607.1.2 [低][設計] `scripts/build_wgsl.ts` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2607.2 [低][実装] `scripts/build_wgsl.ts` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2607.2.1 [低][実装] `scripts/build_wgsl.ts` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2607.2.2 [低][検証] `scripts/build_wgsl.ts` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2607.3 [低][CI] `scripts/build_wgsl.ts` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2607.3.1 [低][CI] `scripts/build_wgsl.ts` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2607.3.2 [低][記録] `scripts/build_wgsl.ts` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2608 [低][ツール][スクリプト] `scripts/calc_imatrix.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/calc_imatrix.py`（155行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2608.1 [低][CI] `scripts/calc_imatrix.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2608.1.1 [低][分析] `scripts/calc_imatrix.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2608.1.2 [低][設計] `scripts/calc_imatrix.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2608.2 [低][実装] `scripts/calc_imatrix.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2608.2.1 [低][実装] `scripts/calc_imatrix.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2608.2.2 [低][検証] `scripts/calc_imatrix.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2608.3 [低][CI] `scripts/calc_imatrix.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2608.3.1 [低][CI] `scripts/calc_imatrix.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2608.3.2 [低][記録] `scripts/calc_imatrix.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2609 [低][ツール][スクリプト] `scripts/check_hf_links.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/check_hf_links.py`（83行・履歴2コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2609.1 [低][CI] `scripts/check_hf_links.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2609.1.1 [低][分析] `scripts/check_hf_links.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2609.1.2 [低][設計] `scripts/check_hf_links.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2609.2 [低][実装] `scripts/check_hf_links.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2609.2.1 [低][実装] `scripts/check_hf_links.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2609.2.2 [低][検証] `scripts/check_hf_links.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2609.3 [低][CI] `scripts/check_hf_links.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2609.3.1 [低][CI] `scripts/check_hf_links.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2609.3.2 [低][記録] `scripts/check_hf_links.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2611 [低][ツール][スクリプト] `scripts/ci/check_workflows.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/ci/check_workflows.py`（33行・履歴2コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2611.1 [低][CI] `scripts/ci/check_workflows.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2611.1.1 [低][分析] `scripts/ci/check_workflows.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2611.1.2 [低][設計] `scripts/ci/check_workflows.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2611.2 [低][実装] `scripts/ci/check_workflows.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2611.2.1 [低][実装] `scripts/ci/check_workflows.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2611.2.2 [低][検証] `scripts/ci/check_workflows.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2611.3 [低][CI] `scripts/ci/check_workflows.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2611.3.1 [低][CI] `scripts/ci/check_workflows.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2611.3.2 [低][記録] `scripts/ci/check_workflows.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2612 [低][ツール][スクリプト] `scripts/convert_hf.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/convert_hf.py`（149行・履歴4コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2612.1 [低][CI] `scripts/convert_hf.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2612.1.1 [低][分析] `scripts/convert_hf.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2612.1.2 [低][設計] `scripts/convert_hf.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2612.2 [低][実装] `scripts/convert_hf.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2612.2.1 [低][実装] `scripts/convert_hf.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2612.2.2 [低][検証] `scripts/convert_hf.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2612.3 [低][CI] `scripts/convert_hf.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2612.3.1 [低][CI] `scripts/convert_hf.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2612.3.2 [低][記録] `scripts/convert_hf.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2613 [低][ツール][スクリプト] `scripts/coverage_report.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/coverage_report.py`（100行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2613.1 [低][CI] `scripts/coverage_report.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2613.1.1 [低][分析] `scripts/coverage_report.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2613.1.2 [低][設計] `scripts/coverage_report.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2613.2 [低][実装] `scripts/coverage_report.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2613.2.1 [低][実装] `scripts/coverage_report.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2613.2.2 [低][検証] `scripts/coverage_report.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2613.3 [低][CI] `scripts/coverage_report.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2613.3.1 [低][CI] `scripts/coverage_report.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2613.3.2 [低][記録] `scripts/coverage_report.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2614 [低][ツール][スクリプト] `scripts/export_catalog.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/export_catalog.ts`（73行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2614.1 [低][CI] `scripts/export_catalog.ts` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2614.1.1 [低][分析] `scripts/export_catalog.ts` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2614.1.2 [低][設計] `scripts/export_catalog.ts` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2614.2 [低][実装] `scripts/export_catalog.ts` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2614.2.1 [低][実装] `scripts/export_catalog.ts` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2614.2.2 [低][検証] `scripts/export_catalog.ts` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2614.3 [低][CI] `scripts/export_catalog.ts` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2614.3.1 [低][CI] `scripts/export_catalog.ts` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2614.3.2 [低][記録] `scripts/export_catalog.ts` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2615 [低][ツール][スクリプト] `scripts/fetch_translations.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/fetch_translations.py`（130行・履歴4コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2615.1 [低][CI] `scripts/fetch_translations.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2615.1.1 [低][分析] `scripts/fetch_translations.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2615.1.2 [低][設計] `scripts/fetch_translations.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2615.2 [低][実装] `scripts/fetch_translations.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2615.2.1 [低][実装] `scripts/fetch_translations.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2615.2.2 [低][検証] `scripts/fetch_translations.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2615.3 [低][CI] `scripts/fetch_translations.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2615.3.1 [低][CI] `scripts/fetch_translations.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2615.3.2 [低][記録] `scripts/fetch_translations.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2618 [低][ツール][スクリプト] `scripts/python_archive.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/python_archive.py`（130行・履歴3コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2618.1 [低][CI] `scripts/python_archive.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2618.1.1 [低][分析] `scripts/python_archive.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2618.1.2 [低][設計] `scripts/python_archive.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2618.2 [低][実装] `scripts/python_archive.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2618.2.1 [低][実装] `scripts/python_archive.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2618.2.2 [低][検証] `scripts/python_archive.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2618.3 [低][CI] `scripts/python_archive.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2618.3.1 [低][CI] `scripts/python_archive.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2618.3.2 [低][記録] `scripts/python_archive.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2619 [低][ツール][スクリプト] `scripts/python_facts.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/python_facts.py`（157行・履歴7コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2619.1 [低][CI] `scripts/python_facts.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2619.1.1 [低][分析] `scripts/python_facts.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2619.1.2 [低][設計] `scripts/python_facts.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2619.2 [低][実装] `scripts/python_facts.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2619.2.1 [低][実装] `scripts/python_facts.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2619.2.2 [低][検証] `scripts/python_facts.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2619.3 [低][CI] `scripts/python_facts.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2619.3.1 [低][CI] `scripts/python_facts.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2619.3.2 [低][記録] `scripts/python_facts.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2620 [低][ツール][スクリプト] `scripts/quantize.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/quantize.py`（148行・履歴7コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2620.1 [低][CI] `scripts/quantize.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2620.1.1 [低][分析] `scripts/quantize.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2620.1.2 [低][設計] `scripts/quantize.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2620.2 [低][実装] `scripts/quantize.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2620.2.1 [低][実装] `scripts/quantize.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2620.2.2 [低][検証] `scripts/quantize.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2620.3 [低][CI] `scripts/quantize.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2620.3.1 [低][CI] `scripts/quantize.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2620.3.2 [低][記録] `scripts/quantize.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2621 [低][ツール][スクリプト] `scripts/serve_dist.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/serve_dist.py`（172行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2621.1 [低][CI] `scripts/serve_dist.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2621.1.1 [低][分析] `scripts/serve_dist.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2621.1.2 [低][設計] `scripts/serve_dist.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2621.2 [低][実装] `scripts/serve_dist.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2621.2.1 [低][実装] `scripts/serve_dist.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2621.2.2 [低][検証] `scripts/serve_dist.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2621.3 [低][CI] `scripts/serve_dist.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2621.3.1 [低][CI] `scripts/serve_dist.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2621.3.2 [低][記録] `scripts/serve_dist.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2623 [低][ツール][スクリプト] `scripts/update_catalog_entry.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/update_catalog_entry.ts`（180行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2623.1 [低][CI] `scripts/update_catalog_entry.ts` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2623.1.1 [低][分析] `scripts/update_catalog_entry.ts` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2623.1.2 [低][設計] `scripts/update_catalog_entry.ts` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2623.2 [低][実装] `scripts/update_catalog_entry.ts` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2623.2.1 [低][実装] `scripts/update_catalog_entry.ts` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2623.2.2 [低][検証] `scripts/update_catalog_entry.ts` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2623.3 [低][CI] `scripts/update_catalog_entry.ts` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2623.3.1 [低][CI] `scripts/update_catalog_entry.ts` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2623.3.2 [低][記録] `scripts/update_catalog_entry.ts` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2625 [低][ツール][スクリプト] `scripts/verify_catalog.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/verify_catalog.py`（49行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

#### T2625.1 [低][CI] `scripts/verify_catalog.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2625.1.1 [低][分析] `scripts/verify_catalog.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2625.1.2 [低][設計] `scripts/verify_catalog.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2625.2 [低][実装] `scripts/verify_catalog.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2625.2.1 [低][実装] `scripts/verify_catalog.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2625.2.2 [低][検証] `scripts/verify_catalog.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2625.3 [低][CI] `scripts/verify_catalog.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2625.3.1 [低][CI] `scripts/verify_catalog.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2625.3.2 [低][記録] `scripts/verify_catalog.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2629 [低][CI][ワークフロー] `.github/workflows/catalog-links.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/catalog-links.yml`（86行・履歴3コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

#### T2629.1 [低][CI] `.github/workflows/catalog-links.yml` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2629.1.1 [低][分析] `.github/workflows/catalog-links.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2629.1.2 [低][設計] `.github/workflows/catalog-links.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2629.2 [低][実装] `.github/workflows/catalog-links.yml` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2629.2.1 [低][実装] `.github/workflows/catalog-links.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2629.2.2 [低][検証] `.github/workflows/catalog-links.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2629.3 [低][CI] `.github/workflows/catalog-links.yml` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2629.3.1 [低][CI] `.github/workflows/catalog-links.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2629.3.2 [低][記録] `.github/workflows/catalog-links.yml` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2630 [低][CI][ワークフロー] `.github/workflows/coi.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/coi.yml`（51行・履歴8コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

#### T2630.1 [低][CI] `.github/workflows/coi.yml` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2630.1.1 [低][分析] `.github/workflows/coi.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2630.1.2 [低][設計] `.github/workflows/coi.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2630.2 [低][実装] `.github/workflows/coi.yml` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2630.2.1 [低][実装] `.github/workflows/coi.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2630.2.2 [低][検証] `.github/workflows/coi.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2630.3 [低][CI] `.github/workflows/coi.yml` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2630.3.1 [低][CI] `.github/workflows/coi.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2630.3.2 [低][記録] `.github/workflows/coi.yml` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2632 [低][CI][ワークフロー] `.github/workflows/draft.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/draft.yml`（61行・履歴13コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

#### T2632.1 [低][CI] `.github/workflows/draft.yml` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2632.1.1 [低][分析] `.github/workflows/draft.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2632.1.2 [低][設計] `.github/workflows/draft.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2632.2 [低][実装] `.github/workflows/draft.yml` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2632.2.1 [低][実装] `.github/workflows/draft.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2632.2.2 [低][検証] `.github/workflows/draft.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2632.3 [低][CI] `.github/workflows/draft.yml` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2632.3.1 [低][CI] `.github/workflows/draft.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2632.3.2 [低][記録] `.github/workflows/draft.yml` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2633 [低][CI][ワークフロー] `.github/workflows/fetch.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/fetch.yml`（90行・履歴11コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

#### T2633.1 [低][CI] `.github/workflows/fetch.yml` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2633.1.1 [低][分析] `.github/workflows/fetch.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2633.1.2 [低][設計] `.github/workflows/fetch.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2633.2 [低][実装] `.github/workflows/fetch.yml` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2633.2.1 [低][実装] `.github/workflows/fetch.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2633.2.2 [低][検証] `.github/workflows/fetch.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2633.3 [低][CI] `.github/workflows/fetch.yml` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2633.3.1 [低][CI] `.github/workflows/fetch.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2633.3.2 [低][記録] `.github/workflows/fetch.yml` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2638 [低][CI][ワークフロー] `.github/workflows/quant-quality.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/quant-quality.yml`（36行・履歴1コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

#### T2638.1 [低][CI] `.github/workflows/quant-quality.yml` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2638.1.1 [低][分析] `.github/workflows/quant-quality.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2638.1.2 [低][設計] `.github/workflows/quant-quality.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2638.2 [低][実装] `.github/workflows/quant-quality.yml` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2638.2.1 [低][実装] `.github/workflows/quant-quality.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2638.2.2 [低][検証] `.github/workflows/quant-quality.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2638.3 [低][CI] `.github/workflows/quant-quality.yml` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2638.3.1 [低][CI] `.github/workflows/quant-quality.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2638.3.2 [低][記録] `.github/workflows/quant-quality.yml` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2639 [低][CI][ワークフロー] `.github/workflows/slow.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/slow.yml`（61行・履歴10コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

#### T2639.1 [低][CI] `.github/workflows/slow.yml` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2639.1.1 [低][分析] `.github/workflows/slow.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2639.1.2 [低][設計] `.github/workflows/slow.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2639.2 [低][実装] `.github/workflows/slow.yml` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2639.2.1 [低][実装] `.github/workflows/slow.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2639.2.2 [低][検証] `.github/workflows/slow.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2639.3 [低][CI] `.github/workflows/slow.yml` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2639.3.1 [低][CI] `.github/workflows/slow.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2639.3.2 [低][記録] `.github/workflows/slow.yml` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2641 [低][CI][ワークフロー] `.github/workflows/threads.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/threads.yml`（56行・履歴12コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

#### T2641.1 [低][CI] `.github/workflows/threads.yml` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2641.1.1 [低][分析] `.github/workflows/threads.yml` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2641.1.2 [低][設計] `.github/workflows/threads.yml` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2641.2 [低][実装] `.github/workflows/threads.yml` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2641.2.1 [低][実装] `.github/workflows/threads.yml` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2641.2.2 [低][検証] `.github/workflows/threads.yml` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2641.3 [低][CI] `.github/workflows/threads.yml` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2641.3.1 [低][CI] `.github/workflows/threads.yml` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2641.3.2 [低][記録] `.github/workflows/threads.yml` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2685 [低][CI][ツール] `Makefile` ターゲット一覧と依存関係グラフの健全性検証（`make -n` ドライランテスト） — 状態: **未着手**
- 背景: Makefile 編集ミスによるビルド破損を防ぐ。

#### T2685.1 [低][CI] `Makefile` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2685.1.1 [低][分析] `Makefile` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2685.1.2 [低][設計] `Makefile` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2685.2 [低][実装] `Makefile` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2685.2.1 [低][実装] `Makefile` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2685.2.2 [低][検証] `Makefile` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2685.3 [低][CI] `Makefile` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2685.3.1 [低][CI] `Makefile` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2685.3.2 [低][記録] `Makefile` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2686 [低][CI][テスト] ロケール依存（`LC_ALL=C` vs `ja_JP.UTF-8`）・タイムゾーン依存（`UTC` vs `Asia/Tokyo`）テストの網羅確認 — 状態: **未着手**
- 背景: 開発機と CI のロケール差によるテスト失敗を防ぐ。

#### T2686.1 [低][CI] `LC_ALL=C` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2686.1.1 [低][分析] `LC_ALL=C` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2686.1.2 [低][設計] `LC_ALL=C` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2686.2 [低][実装] `LC_ALL=C` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2686.2.1 [低][実装] `LC_ALL=C` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2686.2.2 [低][検証] `LC_ALL=C` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2686.3 [低][CI] `LC_ALL=C` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2686.3.1 [低][CI] `LC_ALL=C` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2686.3.2 [低][記録] `LC_ALL=C` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-8 BOM 混入禁止・実行権限ビット検査の軽量リント追加 — 状態: **未着手**
- 背景: Windows 環境混入時のスクリプト破損を防ぐ。

#### T2687.1 [低][CI] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2687.1.1 [低][分析] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2687.1.2 [低][設計] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2687.2 [低][実装] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2687.2.1 [低][実装] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2687.2.2 [低][検証] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2687.3 [低][CI] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2687.3.1 [低][CI] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2687.3.2 [低][記録] 「### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-…」 の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2688 [低][CI][テスト] `tests/make/` 配下のビルド・生成物テストのキャッシュ汚染耐性確認 — 状態: **未着手**
- 背景: 前回ビルド残骸に依存する隠れ結合を防ぐ。

#### T2688.1 [低][CI] `tests/make/` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2688.1.1 [低][分析] `tests/make/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2688.1.2 [低][設計] `tests/make/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2688.2 [低][実装] `tests/make/` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2688.2.1 [低][実装] `tests/make/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2688.2.2 [低][検証] `tests/make/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2688.3 [低][CI] `tests/make/` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2688.3.1 [低][CI] `tests/make/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2688.3.2 [低][記録] `tests/make/` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2689 [低][CI][テスト] 夜間スケジュール実行（`cron`）の時刻分散と GitHub Actions 混雑回避再点検 — 状態: **未着手**
- 背景: 夜間ジョブのキュー滞留を減らす。

#### T2689.1 [低][CI] `cron` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2689.1.1 [低][分析] `cron` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2689.1.2 [低][設計] `cron` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2689.2 [低][実装] `cron` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2689.2.1 [低][実装] `cron` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2689.2.2 [低][検証] `cron` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2689.3 [低][CI] `cron` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2689.3.1 [低][CI] `cron` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2689.3.2 [低][記録] `cron` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2690 [低][CI][テスト] CI アーティファクト保持期間（7日/30日）の最適化によるストレージ使用量抑制 — 状態: **未着手**
- 背景: 不要な長期アーティファクト蓄積を防ぐ。

#### T2690.1 [低][CI] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2690.1.1 [低][分析] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2690.1.2 [低][設計] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2690.2 [低][実装] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2690.2.1 [低][実装] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2690.2.2 [低][検証] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2690.3 [低][CI] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2690.3.1 [低][CI] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2690.3.2 [低][記録] 「### T2690 [低][CI][テスト] CI アーティファクト保持期間（7…」 の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2691 [低][CI][テスト] テスト内の一時ファイル生成がすべて `os.tmpdir()` / `tmp_path` を使いリポジトリ内を汚さないことの自動検査 — 状態: **未着手**
- 背景: 作業ツリー汚染を完全に防ぐ。

#### T2691.1 [低][CI] `os.tmpdir()` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2691.1.1 [低][分析] `os.tmpdir()` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2691.1.2 [低][設計] `os.tmpdir()` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2691.2 [低][実装] `os.tmpdir()` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2691.2.1 [低][実装] `os.tmpdir()` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2691.2.2 [低][検証] `os.tmpdir()` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2691.3 [低][CI] `os.tmpdir()` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2691.3.1 [低][CI] `os.tmpdir()` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2691.3.2 [低][記録] `os.tmpdir()` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2692 [低][CI][テスト] `tests/contracts/` のテスト命名・タグ規約統一と実行時間上位ファイルの最適化 — 状態: **未着手**
- 背景: 86 本の契約テストの見通しと速度を改善する。

#### T2692.1 [低][CI] `tests/contracts/` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2692.1.1 [低][分析] `tests/contracts/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2692.1.2 [低][設計] `tests/contracts/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2692.2 [低][実装] `tests/contracts/` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2692.2.1 [低][実装] `tests/contracts/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2692.2.2 [低][検証] `tests/contracts/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2692.3 [低][CI] `tests/contracts/` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2692.3.1 [低][CI] `tests/contracts/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2692.3.2 [低][記録] `tests/contracts/` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2693 [低][CI][テスト] `tests/runtime/` 59 本のテストのカバレッジ重複整理と不足パス補完 — 状態: **未着手**
- 背景: ランタイムテストの効率と検出力を両立する。

#### T2693.1 [低][CI] `tests/runtime/` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2693.1.1 [低][分析] `tests/runtime/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2693.1.2 [低][設計] `tests/runtime/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2693.2 [低][実装] `tests/runtime/` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2693.2.1 [低][実装] `tests/runtime/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2693.2.2 [低][検証] `tests/runtime/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2693.3 [低][CI] `tests/runtime/` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2693.3.1 [低][CI] `tests/runtime/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2693.3.2 [低][記録] `tests/runtime/` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2694 [低][CI][テスト] `tests/browser/` 27 本のテストに対する Chromium / Firefox / WebKit 3 エンジン対応マトリクス表整備 — 状態: **未着手**
- 背景: どのテストがどのエンジンでスキップされているか可視化する。

#### T2694.1 [低][CI] `tests/browser/` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2694.1.1 [低][分析] `tests/browser/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2694.1.2 [低][設計] `tests/browser/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2694.2 [低][実装] `tests/browser/` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2694.2.1 [低][実装] `tests/browser/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2694.2.2 [低][検証] `tests/browser/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2694.3 [低][CI] `tests/browser/` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2694.3.1 [低][CI] `tests/browser/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2694.3.2 [低][記録] `tests/browser/` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2695 [低][CI][テスト] GitHub Pages デプロイ後のライブサイト外形監視（主要 3 ページ `/`, `/benchmark/`, `/decide/` + 主要アセット HTTP 200）自動化 — 状態: **未着手**
- 背景: デプロイ直後の配信障害を即時検知する。

#### T2695.1 [低][CI] `/` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2695.1.1 [低][分析] `/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2695.1.2 [低][設計] `/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2695.2 [低][実装] `/` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2695.2.1 [低][実装] `/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2695.2.2 [低][検証] `/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2695.3 [低][CI] `/` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2695.3.1 [低][CI] `/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2695.3.2 [低][記録] `/` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2696 [低][CI][ドキュメント] CI ワークフロー一覧・トリガー条件・失敗時対応プレイブックを `docs/notes/` に整理 — 状態: **未着手**
- 背景: 運用・保守性を高める。

#### T2696.1 [低][CI] `docs/notes/` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2696.1.1 [低][分析] `docs/notes/` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2696.1.2 [低][設計] `docs/notes/` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2696.2 [低][実装] `docs/notes/` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2696.2.1 [低][実装] `docs/notes/` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2696.2.2 [低][検証] `docs/notes/` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2696.3 [低][CI] `docs/notes/` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2696.3.1 [低][CI] `docs/notes/` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2696.3.2 [低][記録] `docs/notes/` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2697 [低][CI][テスト] `tests/unit/test_python_ts_boundary.py` のファイル数集計と除外ルール妥当性の定期監査 — 状態: **未着手**
- 背景: 境界ゲートの形骸化を防ぐ。

#### T2697.1 [低][CI] `tests/unit/test_python_ts_boundary.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2697.1.1 [低][分析] `tests/unit/test_python_ts_boundary.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2697.1.2 [低][設計] `tests/unit/test_python_ts_boundary.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2697.2 [低][実装] `tests/unit/test_python_ts_boundary.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2697.2.1 [低][実装] `tests/unit/test_python_ts_boundary.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2697.2.2 [低][検証] `tests/unit/test_python_ts_boundary.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2697.3 [低][CI] `tests/unit/test_python_ts_boundary.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2697.3.1 [低][CI] `tests/unit/test_python_ts_boundary.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2697.3.2 [低][記録] `tests/unit/test_python_ts_boundary.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2698 [低][CI][テスト] `scripts/gen_changelog.py` の大規模タスク数（1500〜3000 件）処理性能と出力可読性検証 — 状態: **未着手**
- 背景: タスク増加後も高速に動作し続けることを保証する。

#### T2698.1 [低][CI] `scripts/gen_changelog.py` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2698.1.1 [低][分析] `scripts/gen_changelog.py` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2698.1.2 [低][設計] `scripts/gen_changelog.py` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2698.2 [低][実装] `scripts/gen_changelog.py` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2698.2.1 [低][実装] `scripts/gen_changelog.py` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2698.2.2 [低][検証] `scripts/gen_changelog.py` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2698.3 [低][CI] `scripts/gen_changelog.py` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2698.3.1 [低][CI] `scripts/gen_changelog.py` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2698.3.2 [低][記録] `scripts/gen_changelog.py` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルスチェック自動サマリ生成スクリプト整備 — 状態: **未着手**
- 背景: CI 全体の健全性を俯瞰できるようにする。

#### T2699.1 [低][CI] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2699.1.1 [低][分析] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2699.1.2 [低][設計] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2699.2 [低][実装] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2699.2.1 [低][実装] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2699.2.2 [低][検証] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2699.3 [低][CI] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2699.3.1 [低][CI] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2699.3.2 [低][記録] 「### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルス…」 の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2700 [低][CI][テスト] テストカバレッジと実行時間のバランス指標（テスト効率スコア）計測導入 — 状態: **未着手**
- 背景: 肥大化を防ぎつつ高品質を維持する。

#### T2700.1 [低][CI] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2700.1.1 [低][分析] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2700.1.2 [低][設計] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2700.2 [低][実装] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2700.2.1 [低][実装] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2700.2.2 [低][検証] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2700.3 [低][CI] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2700.3.1 [低][CI] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2700.3.2 [低][記録] 「### T2700 [低][CI][テスト] テストカバレッジと実行時間のバラン…」 の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2823 [低][RAG] RAG インデックスのインクリメンタル追加・個別ファイル削除時の再構築コスト最小化 — 状態: **未着手**
- 背景: 1 ファイル追加ごとに全ファイル再埋め込みする無駄を省く。

#### T2823.1 [低][RAG] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2823.1.1 [低][分析] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2823.1.2 [低][設計] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2823.2 [低][RAG] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2823.2.1 [低][実装] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2823.2.2 [低][整合] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2823.3 [低][検証] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2823.3.1 [低][テスト] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2823.3.2 [低][CI] 「### T2823 [低][RAG] RAG インデックスのインクリメンタル追加…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決・キーワード抽出）の小型モデル向け軽量実装評価 — 状態: **未着手**
- 背景: 「それについて詳しく」等のフォローアップ質問検索精度を高める。

#### T2824.1 [低][RAG] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2824.1.1 [低][分析] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2824.1.2 [低][設計] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2824.2 [低][RAG] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2824.2.1 [低][実装] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2824.2.2 [低][整合] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2824.3 [低][検証] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2824.3.1 [低][テスト] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2824.3.2 [低][CI] 「### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未満）時のフォールバックプロンプト（資料外であることを明示）検証 — 状態: **未着手**
- 背景: 無関係チャンク注入による誤回答を防ぐ。

#### T2825.1 [低][RAG] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2825.1.1 [低][分析] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2825.1.2 [低][設計] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2825.2 [低][RAG] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2825.2.1 [低][実装] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2825.2.2 [低][整合] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2825.3 [低][検証] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2825.3.1 [低][テスト] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2825.3.2 [低][CI] 「### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チャンク先頭へ自動付与する表形式チャンカーテスト — 状態: **未着手**
- 背景: 表の後半行でも列名を失わずに回答できるようにする。

#### T2826.1 [低][RAG] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2826.1.1 [低][分析] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2826.1.2 [低][設計] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2826.2 [低][RAG] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2826.2.1 [低][実装] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2826.2.2 [低][整合] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2826.3 [低][検証] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2826.3.1 [低][テスト] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2826.3.2 [低][CI] 「### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2827 [低][RAG] JSON / YAML 設定ファイル添付時のパス階層（`a.b.c`）保持チャンキングテスト — 状態: **未着手**
- 背景: 設定ファイル質問の正確性を上げる。

#### T2827.1 [低][RAG] `a.b.c` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2827.1.1 [低][分析] `a.b.c` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2827.1.2 [低][設計] `a.b.c` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2827.2 [低][RAG] `a.b.c` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2827.2.1 [低][実装] `a.b.c` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2827.2.2 [低][整合] `a.b.c` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2827.3 [低][検証] `a.b.c` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2827.3.1 [低][テスト] `a.b.c` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2827.3.2 [低][CI] `a.b.c` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボリック索引ブースト評価 — 状態: **未着手**
- 背景: 関数名検索の再現率を高める。

#### T2828.1 [低][RAG] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2828.1.1 [低][分析] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2828.1.2 [低][設計] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2828.2 [低][RAG] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2828.2.1 [低][実装] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2828.2.2 [低][整合] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2828.3 [低][検証] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2828.3.1 [低][テスト] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2828.3.2 [低][CI] 「### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）時の自動再インデックスと通知テスト — 状態: **未着手**
- 背景: 別埋め込み空間のベクトル比較エラーを防ぐ。

#### T2829.1 [低][RAG] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2829.1.1 [低][分析] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2829.1.2 [低][設計] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2829.2 [低][RAG] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2829.2.1 [低][実装] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2829.2.2 [低][整合] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2829.3 [低][検証] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2829.3.1 [低][テスト] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2829.3.2 [低][CI] 「### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操作・一括削除・サイズ合計表示の a11y 検証 — 状態: **未着手**
- 背景: 支援技術での RAG 操作性を確保する。

#### T2830.1 [低][RAG] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2830.1.1 [低][分析] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2830.1.2 [低][設計] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2830.2 [低][RAG] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2830.2.1 [低][実装] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2830.2.2 [低][整合] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2830.3 [低][検証] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2830.3.1 [低][テスト] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2830.3.2 [低][CI] 「### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰り返し JSON 生成時のコンパイル時間ゼロ化検証 — 状態: **未着手**
- 背景: バッチ構造化抽出を高速化する。

#### T2838.1 [低][構造化出力] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2838.1.1 [低][分析] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2838.1.2 [低][設計] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2838.2 [低][構造化出力] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2838.2.1 [低][実装] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2838.2.2 [低][整合] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2838.3 [低][検証] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2838.3.1 [低][テスト] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2838.3.2 [低][CI] 「### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）での再帰制限・スタック安全ガードテスト — 状態: **未着手**
- 背景: 極端なスキーマでのスタック溢れを防ぐ。

#### T2839.1 [低][構造化出力] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2839.1.1 [低][分析] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2839.1.2 [低][設計] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2839.2 [低][構造化出力] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2839.2.1 [低][実装] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2839.2.2 [低][整合] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2839.3 [低][検証] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2839.3.1 [低][テスト] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2839.3.2 [低][CI] 「### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2840 [低][構造化出力] TypeScript 型定義またはサンプル JSON からの簡易 JSON Schema 自動推定ヘルパ検討 — 状態: **未着手**
- 背景: ユーザーの構造化出力設定負担を下げる。

#### T2840.1 [低][構造化出力] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2840.1.1 [低][分析] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2840.1.2 [低][設計] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2840.2 [低][構造化出力] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2840.2.1 [低][実装] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2840.2.2 [低][整合] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2840.3 [低][検証] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2840.3.1 [低][テスト] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2840.3.2 [低][CI] 「### T2840 [低][構造化出力] TypeScript 型定義またはサン…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・JSON/CSV ワンクリックダウンロード UI 検討 — 状態: **未着手**
- 背景: 抽出データの二次利用をスムーズにする。

#### T2841.1 [低][構造化出力] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2841.1.1 [低][分析] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2841.1.2 [低][設計] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2841.2 [低][構造化出力] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2841.2.1 [低][実装] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2841.2.2 [低][整合] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2841.3 [低][検証] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2841.3.1 [低][テスト] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2841.3.2 [低][CI] 「### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・J…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2842 [低][構造化出力] 正規表現 `pattern` 制約の文字クラス（Unicode プロパティ・日本語範囲）対応境界テスト — 状態: **未着手**
- 背景: 日本語パターン制約での予期せぬ失敗を防ぐ。

#### T2842.1 [低][構造化出力] `pattern` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2842.1.1 [低][分析] `pattern` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2842.1.2 [低][設計] `pattern` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2842.2 [低][構造化出力] `pattern` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2842.2.1 [低][実装] `pattern` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2842.2.2 [低][整合] `pattern` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2842.3 [低][検証] `pattern` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2842.3.1 [低][テスト] `pattern` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2842.3.2 [低][CI] `pattern` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2843 [低][構造化出力] JSON Schema `date` / `date-time` / `email` / `uri` フォーマットプリセットの文法テスト — 状態: **未着手**
- 背景: 頻出フォーマットの品質を保証する。

#### T2843.1 [低][構造化出力] `date` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2843.1.1 [低][分析] `date` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2843.1.2 [低][設計] `date` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2843.2 [低][構造化出力] `date` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2843.2.1 [低][実装] `date` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2843.2.2 [低][整合] `date` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2843.3 [低][検証] `date` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2843.3.1 [低][テスト] `date` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2843.3.2 [低][CI] `date` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライブバリデーションと完了時 100% 適合バッジ表示 — 状態: **未着手**
- 背景: 出力の妥当性を視覚的に伝える。

#### T2844.1 [低][構造化出力] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2844.1.1 [低][分析] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2844.1.2 [低][設計] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2844.2 [低][構造化出力] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2844.2.1 [低][実装] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2844.2.2 [低][整合] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2844.3 [低][検証] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2844.3.1 [低][テスト] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2844.3.2 [低][CI] 「### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL / NDJSON）文法モードのテスト追加 — 状態: **未着手**
- 背景: 大量レコード抽出ニーズに対応する。

#### T2845.1 [低][構造化出力] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2845.1.1 [低][分析] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2845.1.2 [低][設計] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2845.2 [低][構造化出力] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2845.2.1 [低][実装] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2845.2.2 [低][整合] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2845.3 [低][検証] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2845.3.1 [低][テスト] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2845.3.2 [低][CI] 「### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2856 [低][ツール] 内蔵計算ツール（高精度 `Decimal` / 数式評価）のゼロ除算・巨大指数（`10**10**10`）防御テスト — 状態: **未着手**
- 背景: DoS 的計算入力を防ぐ。

#### T2856.1 [低][CI] `Decimal` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2856.1.1 [低][分析] `Decimal` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2856.1.2 [低][設計] `Decimal` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2856.2 [低][実装] `Decimal` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2856.2.1 [低][実装] `Decimal` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2856.2.2 [低][検証] `Decimal` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2856.3 [低][CI] `Decimal` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2856.3.1 [低][CI] `Decimal` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2856.3.2 [低][記録] `Decimal` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイムゾーン反映とテスト用固定時刻注入対応 — 状態: **未着手**
- 背景: 環境非依存の決定論的テストを実現する。

#### T2857.1 [低][CI] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2857.1.1 [低][分析] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2857.1.2 [低][設計] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2857.2 [低][実装] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2857.2.1 [低][実装] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2857.2.2 [低][検証] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2857.3 [低][CI] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2857.3.1 [低][CI] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2857.3.2 [低][記録] 「### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイ…」 の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（接続中/切断/エラー）の設定パネル表示整備 — 状態: **未着手**
- 背景: 接続状態を一目で確認できるようにする。

#### T2858.1 [低][MCP] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2858.1.1 [低][分析] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2858.1.2 [低][設計] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2858.2 [低][MCP] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2858.2.1 [低][実装] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2858.2.2 [低][整合] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2858.3 [低][検証] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2858.3.1 [低][テスト] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2858.3.2 [低][CI] 「### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2859 [低][コード実行] サンドボックス内で添付 CSV / JSON ファイルを読み取り専用マウントしてデータ分析できる連携検証 — 状態: **未着手**
- 背景: ローカルデータ分析ユースケースを安全に強化する。

#### T2859.1 [低][コード実行] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2859.1.1 [低][分析] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2859.1.2 [低][設計] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2859.2 [低][コード実行] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2859.2.1 [低][実装] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2859.2.2 [低][整合] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2859.3 [低][検証] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2859.3.1 [低][テスト] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2859.3.2 [低][CI] 「### T2859 [低][コード実行] サンドボックス内で添付 CSV / J…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2860 [低][コード実行] サンドボックスリセット（「Python 状態を初期化」）ボタンと変数クリア確認テスト — 状態: **未着手**
- 背景: セッション汚染をワンタップで解消できるようにする。

#### T2860.1 [低][コード実行] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2860.1.1 [低][分析] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2860.1.2 [低][設計] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2860.2 [低][コード実行] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2860.2.1 [低][実装] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2860.2.2 [低][整合] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2860.3 [低][検証] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2860.3.1 [低][テスト] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2860.3.2 [低][CI] 「### T2860 [低][コード実行] サンドボックスリセット（「Python…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2881 [低][マルチモーダル] 画像添付時の推定トークン消費量事前表示（`#context-meter` 反映） — 状態: **未着手**
- 背景: コンテキスト圧迫を送信前に把握できるようにする。

#### T2881.1 [低][マルチモーダル] `#context-meter` の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2881.1.1 [低][分析] `#context-meter` の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2881.1.2 [低][設計] `#context-meter` の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2881.2 [低][マルチモーダル] `#context-meter` の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2881.2.1 [低][実装] `#context-meter` の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2881.2.2 [低][整合] `#context-meter` の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2881.3 [低][検証] `#context-meter` の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2881.3.1 [低][テスト] `#context-meter` の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2881.3.2 [低][CI] `#context-meter` の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（無音・マイクミュート検知） — 状態: **未着手**
- 背景: マイクが無音のまま録音してしまう失敗を防ぐ。

#### T2882.1 [低][マルチモーダル] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2882.1.1 [低][分析] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2882.1.2 [低][設計] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2882.2 [低][マルチモーダル] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2882.2.1 [低][実装] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2882.2.2 [低][整合] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2882.3 [低][検証] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2882.3.1 [低][テスト] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2882.3.2 [低][CI] 「### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィラー除去ポストプロセスオプション評価 — 状態: **未着手**
- 背景: 文字起こしの読みやすさを高める。

#### T2883.1 [低][マルチモーダル] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2883.1.1 [低][分析] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2883.1.2 [低][設計] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2883.2 [低][マルチモーダル] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2883.2.1 [低][実装] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2883.2.2 [低][整合] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2883.3 [低][検証] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2883.3.1 [低][テスト] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2883.3.2 [低][CI] 「### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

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

### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段落ハイライト表示検討 — 状態: **未着手**
- 背景: 長文読み上げ時の追従性を高める。

#### T2885.1 [低][マルチモーダル] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2885.1.1 [低][分析] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2885.1.2 [低][設計] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2885.2 [低][マルチモーダル] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2885.2.1 [低][実装] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2885.2.2 [低][整合] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2885.3 [低][検証] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2885.3.1 [低][テスト] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2885.3.2 [低][CI] 「### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャット出力内の英文を部分選択して翻訳）検討 — 状態: **未着手**
- 背景: 英語モデル応答の読解を助ける。

#### T2886.1 [低][翻訳] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2886.1.1 [低][分析] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2886.1.2 [低][設計] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2886.2 [低][翻訳] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2886.2.1 [低][実装] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2886.2.2 [低][整合] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2886.3 [低][検証] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2886.3.1 [低][テスト] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2886.3.2 [低][CI] 「### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャッ…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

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

### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ要約・ローカル軽量処理）の品質調整 — 状態: **未着手**
- 背景: 履歴一覧の見分けやすさを上げる。

#### T2888.1 [低][UI] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2888.1.1 [低][モバイル] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2888.1.2 [低][a11y] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2888.2 [低][UI] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2888.2.1 [低][実装] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2888.2.2 [低][i18n] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2888.3 [低][検証] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2888.3.1 [低][テスト] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2888.3.2 [低][ブラウザ] 「### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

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

### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間・tok/s・トークン数並列サマリ表示 — 状態: **未着手**
- 背景: モデル比較判断を直感的にする。

#### T2890.1 [低][UI] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2890.1.1 [低][モバイル] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2890.1.2 [低][a11y] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2890.2 [低][UI] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2890.2.1 [低][実装] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2890.2.2 [低][i18n] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2890.3 [低][検証] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2890.3.1 [低][テスト] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2890.3.2 [低][ブラウザ] 「### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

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

### T1898 [低][WebGPU][安定性] WebGPU `device.destroy()` 呼び出し後の遅延コールバック・保留中 `mapAsync` の安全なキャンセル処理検証 — 状態: **未着手**
- 背景: 画面離脱・モデル切替時の `AbortError` 未捕捉を防ぐ。

#### T1898.1 [低][調査] `device.destroy()` のブラウザ実装状況（Chrome / Firefox / Safari 既定有効化）定期追跡 — 状態: **保留**
##### T1898.1.1 [低][調査] WebAssembly Relaxed/FP16 (`f16x8`) 提案の標準化ステータスと主要 3 エンジン実装状況確認 — 状態: **保留**
##### T1898.1.2 [低][設計] 再開条件を満たした際の活性値帯域・float16 原本での理論ゲイン再見積もり — 状態: **保留**

#### T1898.2 [低][WASM] `device.destroy()` のプロトタイプカーネル設計と数値誤差境界定義 — 状態: **保留**
##### T1898.2.1 [低][WASM] `kernels/` 向け `f16x8` ドット積・フォールバック分岐インターフェース設計 — 状態: **保留**
##### T1898.2.2 [低][精度] f16 活性丸めによるパープレキシティ・最大誤差許容基準の策定 — 状態: **保留**

#### T1898.3 [低][検証] `device.destroy()` の実機ベンチマーク評価と採用可否判定 — 状態: **保留**
##### T1898.3.1 [低][ベンチマーク] ARM64 / x86_64 実機での f32 vs f16 活性スループット比較計測 — 状態: **保留**
##### T1898.3.2 [低][記録] 計測結果の `docs/notes/learned/cpu-kernels.md` 記録と本採用/継続保留判定 — 状態: **保留**

## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
