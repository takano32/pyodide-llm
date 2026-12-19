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
- [ ] T3164 [高][性能][本番] 本番 `/` の Lighthouse Performance ≥ 90 達成（Desktop CLS 解消・初期 TBT 削減・`T3144.2.3` 最終認定完了） — 未着手
  - [ ] T3164.1 [高][UI] Desktop 初期 CLS（`0.164` → `≤ 0.05`）解消 — 未着手
    - [ ] T3164.1.1 [高][UI] `index.html` の `<section class="intro">` へ初期 `data-language="ja"`（`<html lang="ja">` 整合）を付与し初期描画時の `p.en` 非表示化シフト（`0.154`）を解消 — 未着手
  - [ ] T3164.2 [高][性能] 初期ロングタスク・TBT（Desktop `790 ms` / Mobile `1,690 ms` → `≤ 200 ms`）削減と本番再認定 — 未着手
    - [ ] T3164.2.1 [高][性能] `src/page/store.ts`・`src/page/mobile-ui.ts`・ワーカー起動の初期同期処理を初回ペイント後（`requestIdleCallback` / タスク分割）へ遅延させメインスレッドのロングタスクを解消 — 未着手
    - [ ] T3164.2.2 [高][公開] デプロイ後の本番 `/` で Lighthouse（Desktop / Mobile）を再実測し Performance ≥ 90・CLS ≤ 0.1・コンソールエラー 0 を確認して `T3144.2.3` を完了認定 — 未着手
- [ ] T3165 [高][CI][ブラウザ] `browsers.yml`（`kernels-in-browser.ts` 404・HF モデル E2E 再検証）全ジョブグリーン化 — 未着手
  - [ ] T3165.1 [高][テスト] `tests/browser/kernels-in-browser.ts` の `_astro/` ハッシュ付き WASM パス対応 — 未着手
    - [ ] T3165.1.1 [高][テスト] `tests/browser/kernels-in-browser.ts` が本番 URL ルート直下の旧パス（`/simdkernel_plain.wasm` 404）ではなく Vite 配信の `_astro/simdkernel_plain.<hash>.wasm`（またはビルド成果物参照）を解決するよう修正 — 未着手
  - [ ] T3165.2 [高][CI] `browsers.yml` 全 OS・HF モデル E2E 再実行とグリーン確認 — 未着手
    - [ ] T3165.2.1 [高][CI] `20f64a067` 以降のデプロイ済み本番 URL（`catalog/generated/index.json` 404 解消済み）および `T3165.1` 修正後に `browsers.yml` を再実行し全 OS・全 HF モデル群のグリーン通過を確認 — 未着手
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

### T3164 [高][性能][本番] 本番 `/` の Lighthouse Performance ≥ 90 達成（Desktop CLS 解消・初期 TBT 削減・`T3144.2.3` 最終認定完了） — 状態: **未着手**
- 背景: `20f64a067` デプロイ後の本番 Lighthouse 実測で `/benchmark/`・`/decide/` は Perf 99〜100・A11y 100・BP 100・SEO 90・エラー 0 を達成した一方 `/` は A11y 100・BP 100・SEO 90・エラー 0 だが Performance が Desktop 65 / Mobile 73（Desktop CLS `0.164`・TBT Desktop `790 ms` / Mobile `1,690 ms`）に留まっている

#### T3164.1 [高][UI] Desktop 初期 CLS（`0.164` → `≤ 0.05`）解消 — 状態: **未着手**
##### T3164.1.1 [高][UI] `index.html` の `<section class="intro">` へ初期 `data-language="ja"`（`<html lang="ja">` 整合）を付与し初期描画時の `p.en` 非表示化シフト（`0.154`）を解消 — 状態: **未着手**
- 背景: `lh-root-desktop-v2.json` の CLS 内訳で `body > main#chat`（`0.087`）と `section.intro > p.en`（`0.067`）が残り CLS の 94% を占めている
- 作業: `index.html` の `<section class="intro">` に `data-language="ja"` を初期設定し `opening.ts` 実行前の 2 言語同時表示によるレイアウトシフトを解消する
- 完了条件: 本番 `/` の Desktop CLS が `0.1` 以下（目標 `≤ 0.05`）になること

#### T3164.2 [高][性能] 初期ロングタスク・TBT（Desktop `790 ms` / Mobile `1,690 ms` → `≤ 200 ms`）削減と本番再認定 — 状態: **未着手**
##### T3164.2.1 [高][性能] `src/page/store.ts`・`src/page/mobile-ui.ts`・ワーカー起動の初期同期処理を初回ペイント後（`requestIdleCallback` / タスク分割）へ遅延させメインスレッドのロングタスクを解消 — 状態: **未着手**
- 背景: Mobile Lighthouse で `store.*.js`（625 ms・ロングタスク 163 ms）・`mobile-ui.*.js`（259 ms）・初期ワーカー/WASM 起動（Unattributable 2,529 ms）により TBT が 1,690 ms に達している
- 作業: 初回ペイントに不要な `store.ts` 初期化・IndexedDB/OPFS 走査・ワーカー起動をタスク分割またはアイドル遅延へ移しメインスレッド専有時間を削減する
- 完了条件: Lighthouse TBT が大幅に削減され Desktop / Mobile とも Performance ≥ 90 を達成すること

##### T3164.2.2 [高][公開] デプロイ後の本番 `/` で Lighthouse（Desktop / Mobile）を再実測し Performance ≥ 90・CLS ≤ 0.1・コンソールエラー 0 を確認して `T3144.2.3` を完了認定 — 状態: **未着手**
- 背景: `docs/notes/milestones/t2998-live-site-readiness.md` の全認定基準を `/`・`/benchmark/`・`/decide/` 全 3 ルートで満たす必要がある
- 作業: デプロイ後に Lighthouse（Desktop / Mobile）を再実測し結果を `docs/notes/milestones/t2998-live-site-readiness.md` へ記録して `T3144.2.3` を完了へ進める
- 完了条件: 全 3 ルートで Perf ≥ 90・A11y ≥ 95・BP ≥ 95・SEO ≥ 90・LCP ≤ 2.5 s・CLS ≤ 0.1・コンソールエラー 0 が記録されていること

### T3165 [高][CI][ブラウザ] `browsers.yml`（`kernels-in-browser.ts` 404・HF モデル E2E 再検証）全ジョブグリーン化 — 状態: **未着手**
- 背景: ラン `50463379665` で 5 OS ジョブ（`ubuntu-latest` / `macos-latest` / `windows-latest` / `ubuntu-24.04-arm` / `windows-11-arm`）が `kernels-in-browser.ts` の `/simdkernel_plain.wasm` 404 で失敗し HF モデル E2E 群もデプロイ前の `catalog/generated/index.json` 404 で失敗した

#### T3165.1 [高][テスト] `tests/browser/kernels-in-browser.ts` の `_astro/` ハッシュ付き WASM パス対応 — 状態: **未着手**
##### T3165.1.1 [高][テスト] `tests/browser/kernels-in-browser.ts` が本番 URL ルート直下の旧パス（`/simdkernel_plain.wasm` 404）ではなく Vite 配信の `_astro/simdkernel_plain.<hash>.wasm`（またはビルド成果物参照）を解決するよう修正 — 状態: **未着手**
- 背景: Vite ビルド移行後に WASM カーネルは `_astro/simdkernel_*.<hash>.wasm` として配信されており ルート直下の `/simdkernel_plain.wasm` は 404 になる
- 作業: `tests/browser/kernels-in-browser.ts` の WASM 取得先を現行配信パス（`_astro/` ハッシュ解決またはビルド出力参照）へ更新する
- 完了条件: `tests/browser/kernels-in-browser.ts` が本番 URL に対して 404 なしで全カーネル検証を通過すること

#### T3165.2 [高][CI] `browsers.yml` 全 OS・HF モデル E2E 再実行とグリーン確認 — 状態: **未着手**
##### T3165.2.1 [高][CI] `20f64a067` 以降のデプロイ済み本番 URL（`catalog/generated/index.json` 404 解消済み）および `T3165.1` 修正後に `browsers.yml` を再実行し全 OS・全 HF モデル群のグリーン通過を確認 — 状態: **未着手**
- 背景: HF モデル E2E 群（`lfm2` 等）はモデル推論自体は正常完了しており 原因だった `catalog/generated/index.json` 404 は `20f64a067` で解消済みである
- 作業: `T3165.1.1` 反映後に `browsers.yml` を再実行し 5 OS ジョブおよび HF モデル群の通過を確認する
- 完了条件: `browsers.yml` の全対象ジョブがコンソールエラー 0 でグリーン通過すること
