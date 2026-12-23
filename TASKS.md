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
- [ ] T3175 [高][推論][WebGPU] `--cpu-ffn` 相当のハイブリッド FFN CPU/RAM オフロード実行（WebGPU Attention + Wasm64 FFN） — 進行中
  - [ ] T3175.1 [高][設計][メモリ] `cpuFfnLayers` 計画・VRAM/RAM 予算計算・GPU 重み除外ルーティング — 完了
    - [ ] T3175.1.1 [高][メモリ] `src/python/engine/cpu_ffn_plan.py`・`src/runtime/forward/alone.ts`・`src/runtime/forward/aloneplan.ts` に `cpuFfnLayers`（末尾 N 層または全層 FFN を GPU バッファから除外する VRAM/RAM 見積もりと配置判定）を追加 — 完了
    - [ ] T3175.1.2 [高][契約] `Matrix.at` の `-1` スキップ契約と `gpuHoles`/`gpuOnlyPlan` 除外ルーティング・`plan-keys-check.ts` 整合を検証 — 完了
  - [ ] T3175.2 [高][推論][WebGPU] WebGPU Attention ↔ Wasm64 FFN ハイブリッド推論ループと数値一致テスト — 完了
    - [ ] T3175.2.1 [高][WebGPU] `src/runtime/gpu/hybrid-ffn.ts`・`tokenrun.ts`・`block.ts`・`block-layers.ts`・`gpusidehelpers.ts` に FFN CPU オフロード層での GPU→CPU hidden state 読み出し・CPU FFN 実行・CPU→GPU 書き戻しパスを実装 — 完了
    - [ ] T3175.2.2 [高][テスト] 全層 GPU / 全層 CPU との合成モデル logits 数値一致テストおよび VRAM 削減量アサーションを追加 — 完了
  - [ ] T3175.3 [中][UI][検証] 詳細設定 UI（`CPU FFN layers` / 自動 VRAM 予算適用）と契約テスト — 未着手
    - [ ] T3175.3.1 [中][UI] 設定シート・Worker オプションに `cpuFfnLayers`（自動/手動層数）と RAM 32 GB 推奨警告を追加し UI 契約テストを通過 — 未着手
- [ ] T3176 [中][推論][高速化] DFlash-2 ブロック拡散ドラフト（`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`）対応 — 未着手
  - [ ] T3176.1 [中][変換] DFlash-2 GGUF ヘッダ・テンソル構造解析と Python 変換/レイアウト対応 — 未着手
    - [ ] T3176.1.1 [中][変換] `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` の実ヘッダを解析し `src/python/convert/`・`src/python/engine/` に DFlash ドラフトのレイアウト定義と変換テストを追加 — 未着手
  - [ ] T3176.2 [中][推論] ターゲット多層 hidden state 抽出と DFlash-2 並列ブロック生成・検証ループ — 未着手
    - [ ] T3176.2.1 [中][推論] ターゲットモデル側の中間層特徴フック（`target_hidden_layers`）と DFlash ブロック拡散ドラフトの並列生成・ターゲット検証ループを `src/python/engine/` に実装し単体テストを追加 — 未着手
  - [ ] T3176.3 [中][カタログ][UI] カタログ `dflash` メタデータ紐付けと Worker/UI 統合 — 未着手
    - [ ] T3176.3.1 [中][カタログ] `catalog/models.json` スキーマへ任意 `hf.dflash` フィールドを追加し Muse Glimmer 1.5 系エントリへ紐付け・Worker/UI トグルと契約テストを通過 — 未着手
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

### T3175 [高][推論][WebGPU] `--cpu-ffn` 相当のハイブリッド FFN CPU/RAM オフロード実行（WebGPU Attention + Wasm64 FFN） — 状態: **進行中**
- 背景: 30B Q4 級モデル（例: `Muse-Glimmer-1.5-30B QAT-Q4_K`）を 2-bit へ落とさず VRAM 8GB/12GB 枠の GPU 環境で動かすため、Attention・KV キャッシュを WebGPU に残したまま指定層の FFN 重みと計算を CPU/RAM（Wasm64 `blockkernel`）へ逃がすハイブリッド実行パスを実装する。

#### T3175.1 [高][設計][メモリ] `cpuFfnLayers` 計画・VRAM/RAM 予算計算・GPU 重み除外ルーティング — 状態: **完了**
##### T3175.1.1 [高][メモリ] `src/python/engine/cpu_ffn_plan.py`・`src/runtime/forward/alone.ts`・`src/runtime/forward/aloneplan.ts` に `cpuFfnLayers`（末尾 N 層または全層 FFN を GPU バッファから除外する VRAM/RAM 見積もりと配置判定）を追加 — 状態: **完了**
##### T3175.1.2 [高][契約] `Matrix.at` の `-1` スキップ契約と `gpuHoles`/`gpuOnlyPlan` 除外ルーティング・`plan-keys-check.ts` 整合を検証 — 状態: **完了**

#### T3175.2 [高][推論][WebGPU] WebGPU Attention ↔ Wasm64 FFN ハイブリッド推論ループと数値一致テスト — 状態: **完了**
##### T3175.2.1 [高][WebGPU] `src/runtime/gpu/hybrid-ffn.ts`・`tokenrun.ts`・`block.ts`・`block-layers.ts`・`gpusidehelpers.ts` に FFN CPU オフロード層での GPU→CPU hidden state 読み出し・CPU FFN 実行・CPU→GPU 書き戻しパスを実装 — 状態: **完了**
##### T3175.2.2 [高][テスト] 全層 GPU / 全層 CPU との合成モデル logits 数値一致テストおよび VRAM 削減量アサーションを追加 — 状態: **完了**

#### T3175.3 [中][UI][検証] 詳細設定 UI（`CPU FFN layers` / 自動 VRAM 予算適用）と契約テスト — 状態: **未着手**
##### T3175.3.1 [中][UI] 設定シート・Worker オプションに `cpuFfnLayers`（自動/手動層数）と RAM 32 GB 推奨警告を追加し UI 契約テストを通過 — 状態: **未着手**

### T3176 [中][推論][高速化] DFlash-2 ブロック拡散ドラフト（`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`）対応 — 状態: **未着手**
- 背景: `uep1up/Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GGUF` に同梱された `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（1.88 GB）等のブロック拡散ドラフトモデルを用いて、ターゲットモデルの中間層特徴を条件入力とした並列ブロック生成・検証による高速化に対応する。

#### T3176.1 [中][変換] DFlash-2 GGUF ヘッダ・テンソル構造解析と Python 変換/レイアウト対応 — 状態: **未着手**
##### T3176.1.1 [中][変換] `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` の実ヘッダを解析し `src/python/convert/`・`src/python/engine/` に DFlash ドラフトのレイアウト定義と変換テストを追加 — 状態: **未着手**

#### T3176.2 [中][推論] ターゲット多層 hidden state 抽出と DFlash-2 並列ブロック生成・検証ループ — 状態: **未着手**
##### T3176.2.1 [中][推論] ターゲットモデル側の中間層特徴フック（`target_hidden_layers`）と DFlash ブロック拡散ドラフトの並列生成・ターゲット検証ループを `src/python/engine/` に実装し単体テストを追加 — 状態: **未着手**

#### T3176.3 [中][カタログ][UI] カタログ `dflash` メタデータ紐付けと Worker/UI 統合 — 状態: **未着手**
##### T3176.3.1 [中][カタログ] `catalog/models.json` スキーマへ任意 `hf.dflash` フィールドを追加し Muse Glimmer 1.5 系エントリへ紐付け・Worker/UI トグルと契約テストを通過 — 状態: **未着手**
