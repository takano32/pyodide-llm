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
- [ ] T3148 [最優先][基盤][CI][契約] 契約単一ソース化・型/静的解析厳格化・CI 高速化とフレーク根絶 — 未着手
  - [ ] T3148.1 [最優先][契約] Python ↔ TypeScript・GPU・ワーカー契約の自動同期化 — 未着手
    - [ ] T3148.1.1 [最優先][契約] `layout_defs.py` ↔ `form.ts`/`plan.ts` 単一ソース化および `ffn.ts`（`!isGateAct`）全 Norm×活性化パリティ網羅 — 未着手
    - [ ] T3148.1.2 [最優先][GPU] `device-key-check.ts`・`shaders-catalogue-check.ts` の静的抽出による自動同期ゲート化 — 未着手
    - [ ] T3148.1.3 [最優先][ワーカー] `worker-fetches-check.ts` / `conversion-*.json` の 1 コマンド再生成化と `isPinnedRevision` 境界テスト拡充 — 未着手
  - [ ] T3148.2 [最優先][CI] `deploy.yml` 240s 未満短縮・シャード平準化・全 1,769 テスト強化 — 未着手
    - [ ] T3148.2.1 [最優先][CI] `deploy.yml` ウォームビルド（506s → 240s 未満）最適化と `deploy.yml`/`tests.yml` キャッシュキー統一 — 未着手
    - [ ] T3148.2.2 [最優先][CI] `format_check` 4 シャード負荷平準化と `sdk-wheel-smoke` 隔離 venv 実行の恒久化 — 未着手
    - [ ] T3148.2.3 [高][テスト] 全 1,769 テストのフレーク排除・高速化・境界/ミューテーション補強・Python 3.14+/Node 26+ 警告ゼロ化 — 未着手
  - [ ] T3148.3 [最優先][静的解析] 全 791 ソースファイルの厳格型・バッファ安全性・セキュリティ監査 — 未着手
    - [ ] T3148.3.1 [最優先][型検査] Python 3.14+ `pyright` strict・`ruff`・`tsc` no-any・`biome` ゼロドリフト維持 — 未着手
    - [ ] T3148.3.2 [高][堅牢性] Pyodide バッファ安全性・TypedArray detach・`AbortSignal`・Worker RPC 耐性・厳格 CSP/COOP/COEP 監査 — 未着手
- [ ] T3149 [最優先][エンジン][モデル] 全 34 量子化型・全 178 ファミリー・全 2,121 モデルの変換/推論/WebGPU/Wasm64 統合保証 — 未着手
  - [ ] T3149.1 [最優先][量子化] 全 34 格納・量子化データ型（`SOURCES`）パリティと数値安全網羅 — 未着手
    - [ ] T3149.1.1 [最優先][量子化] `SOURCES` 全 34 型と `superblocks.json` の pytest 自動網羅ゲートおよび NaN/Inf/切り詰め境界検証 — 未着手
    - [ ] T3149.1.2 [高][WASM][GPU] WASM SIMD / Relaxed SIMD / Wasm64 および WebGPU WGSL（Dawn/Metal/D3D/Vulkan）逆量子化パリティ・精度評価 — 未着手
  - [ ] T3149.2 [最優先][カタログ][変換] 全 2,121 モデル・`format_check.py`・トークナイザ・ストリーム変換整合 — 未着手
    - [ ] T3149.2.1 [最優先][カタログ] `UNCONVERTIBLE` 定義一元化と `catalog/models.json`・`recipes.json`（`<think>`/BOS/ライセンス）自動差分監査 — 未着手
    - [ ] T3149.2.2 [最優先][トークナイザ] プリトークナイザ宣言的レジストリ化・`cut` KeyError 防止・UTF-8 サロゲートペア/Jinja 往復検証 — 未着手
    - [ ] T3149.2.3 [高][変換] 分割 Safetensors レジューム（`shard_ahead`/`total_ahead`）・GGUF（MLA `head_dim`/Pure-MoE/YaRN）整合検証横展開 — 未着手
  - [ ] T3149.3 [最優先][エンジン][GPU] 全 178 ファミリー推論パリティ・WebGPU 安定化・Wasm64 メモリ制御 — 未着手
    - [ ] T3149.3.1 [最優先][エンジン] `classic_ops.py` 全活性化検証と `smoke/kernels.ts` 統一・NoPE/SSM 状態保持・4K/8K 長文ドリフト検証 — 未着手
    - [ ] T3149.3.2 [高][WebGPU][WASM] WebKit `GPUDevice` 解放回帰ゲート・`gpuFit`/`timestamp-query`・Wasm64 RAM 警告/スレッド探索/OPFS 競合耐性 — 未着手
    - [ ] T3149.3.3 [中][機能] 生成制御（JSON Schema/ツール/DRY/XTC）・RAG・マルチモーダル・翻訳・KV スナップショット横断検証 — 未着手
- [ ] T3150 [高][製品][運用] SDK/MCP・UI/UX・全 73 文書同期および `T3148`〜`T3150` 総合最終認定 — 未着手
  - [ ] T3150.1 [高][SDK][運用] Pure-Python SDK・MCP・worktree DX・履歴回帰監査自動化 — 未着手
    - [ ] T3150.1.1 [最優先][SDK] `pyproject.toml` サブパッケージ自動検出・wheel 梱包検証・MCP 6 ツール JSON-RPC 異常系網羅 — 未着手
    - [ ] T3150.1.2 [中][運用] worktree `src/runtime/built/` 自動案内統一と過去変更履歴（頻出上位 25 ファイル）リグレッション監査定常化 — 未着手
  - [ ] T3150.2 [高][UI][UX] チャット・`/decide/`・`/benchmark/`・`/models/` 品質強化とバンドル最適化 — 未着手
    - [ ] T3150.2.1 [高][UI] `/decide/` モバイル横溢れ・COI リロード競合・`#chat` ウィンドウイング E2E 保護 — 未着手
    - [ ] T3150.2.2 [中][UX] カタログ遅延チャンク分割・長時間稼働メモリリーク・a11y/i18n/オフライン PWA 通し検証 — 未着手
  - [ ] T3150.3 [終盤][認定] 全 73 文書同期・台帳保守性・総合最終認定レポート作成 — 未着手
    - [ ] T3150.3.1 [中][文書] `docs/` 全 73 文書と実装・`support_report` の乖離ゼロ監査および台帳検証強化 — 未着手
    - [ ] T3150.3.2 [終盤][記録] 全 CI（`Deploy` + `Tests full=true`）通過確認・`docs/notes/milestones/t3150-final-certification.md` 作成・`CHANGELOG.md` 同期 — 未着手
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

### T3148 [最優先][基盤][CI][契約] 契約単一ソース化・型/静的解析厳格化・CI 高速化とフレーク根絶 — 状態: **未着手**
- 概要: 過去変更履歴で頻発した Python↔TS/GPU/ワーカー契約ドリフトの自動同期化・`deploy.yml` 240s 未満短縮・全 1,769 テスト強化・全 791 ファイル静的監査を統合実施する。

#### T3148.1 [最優先][契約] Python ↔ TypeScript・GPU・ワーカー契約の自動同期化 — 状態: **未着手**
##### T3148.1.1 [最優先][契約] `layout_defs.py` ↔ `form.ts`/`plan.ts` 単一ソース化および `ffn.ts`（`!isGateAct`）全 Norm×活性化パリティ網羅 — 状態: **未着手**
##### T3148.1.2 [最優先][GPU] `device-key-check.ts`・`shaders-catalogue-check.ts` の静的抽出による自動同期ゲート化 — 状態: **未着手**
##### T3148.1.3 [最優先][ワーカー] `worker-fetches-check.ts` / `conversion-*.json` の 1 コマンド再生成化と `isPinnedRevision` 境界テスト拡充 — 状態: **未着手**

#### T3148.2 [最優先][CI] `deploy.yml` 240s 未満短縮・シャード平準化・全 1,769 テスト強化 — 状態: **未着手**
##### T3148.2.1 [最優先][CI] `deploy.yml` ウォームビルド（506s → 240s 未満）最適化と `deploy.yml`/`tests.yml` キャッシュキー統一 — 状態: **未着手**
##### T3148.2.2 [最優先][CI] `format_check` 4 シャード負荷平準化と `sdk-wheel-smoke` 隔離 venv 実行の恒久化 — 状態: **未着手**
##### T3148.2.3 [高][テスト] 全 1,769 テストのフレーク排除・高速化・境界/ミューテーション補強・Python 3.14+/Node 26+ 警告ゼロ化 — 状態: **未着手**

#### T3148.3 [最優先][静的解析] 全 791 ソースファイルの厳格型・バッファ安全性・セキュリティ監査 — 状態: **未着手**
##### T3148.3.1 [最優先][型検査] Python 3.14+ `pyright` strict・`ruff`・`tsc` no-any・`biome` ゼロドリフト維持 — 状態: **未着手**
##### T3148.3.2 [高][堅牢性] Pyodide バッファ安全性・TypedArray detach・`AbortSignal`・Worker RPC 耐性・厳格 CSP/COOP/COEP 監査 — 状態: **未着手**

### T3149 [最優先][エンジン][モデル] 全 34 量子化型・全 178 ファミリー・全 2,121 モデルの変換/推論/WebGPU/Wasm64 統合保証 — 状態: **未着手**
- 概要: 量子化データ型・カタログ/トークナイザ/変換・モデルファミリー推論パリティ・WebGPU/Wasm64 メモリ制御を体系的に網羅保証する。

#### T3149.1 [最優先][量子化] 全 34 格納・量子化データ型（`SOURCES`）パリティと数値安全網羅 — 状態: **未着手**
##### T3149.1.1 [最優先][量子化] `SOURCES` 全 34 型と `superblocks.json` の pytest 自動網羅ゲートおよび NaN/Inf/切り詰め境界検証 — 状態: **未着手**
##### T3149.1.2 [高][WASM][GPU] WASM SIMD / Relaxed SIMD / Wasm64 および WebGPU WGSL（Dawn/Metal/D3D/Vulkan）逆量子化パリティ・精度評価 — 状態: **未着手**

#### T3149.2 [最優先][カタログ][変換] 全 2,121 モデル・`format_check.py`・トークナイザ・ストリーム変換整合 — 状態: **未着手**
##### T3149.2.1 [最優先][カタログ] `UNCONVERTIBLE` 定義一元化と `catalog/models.json`・`recipes.json`（`<think>`/BOS/ライセンス）自動差分監査 — 状態: **未着手**
##### T3149.2.2 [最優先][トークナイザ] プリトークナイザ宣言的レジストリ化・`cut` KeyError 防止・UTF-8 サロゲートペア/Jinja 往復検証 — 状態: **未着手**
##### T3149.2.3 [高][変換] 分割 Safetensors レジューム（`shard_ahead`/`total_ahead`）・GGUF（MLA `head_dim`/Pure-MoE/YaRN）整合検証横展開 — 状態: **未着手**

#### T3149.3 [最優先][エンジン][GPU] 全 178 ファミリー推論パリティ・WebGPU 安定化・Wasm64 メモリ制御 — 状態: **未着手**
##### T3149.3.1 [最優先][エンジン] `classic_ops.py` 全活性化検証と `smoke/kernels.ts` 統一・NoPE/SSM 状態保持・4K/8K 長文ドリフト検証 — 状態: **未着手**
##### T3149.3.2 [高][WebGPU][WASM] WebKit `GPUDevice` 解放回帰ゲート・`gpuFit`/`timestamp-query`・Wasm64 RAM 警告/スレッド探索/OPFS 競合耐性 — 状態: **未着手**
##### T3149.3.3 [中][機能] 生成制御（JSON Schema/ツール/DRY/XTC）・RAG・マルチモーダル・翻訳・KV スナップショット横断検証 — 状態: **未着手**

### T3150 [高][製品][運用] SDK/MCP・UI/UX・全 73 文書同期および `T3148`〜`T3150` 総合最終認定 — 状態: **未着手**
- 概要: Pure-Python SDK/MCP・フロントエンド UI/UX・ドキュメント/台帳保守性を仕上げ、`T3148`〜`T3150` の総合最終認定を行う。

#### T3150.1 [高][SDK][運用] Pure-Python SDK・MCP・worktree DX・履歴回帰監査自動化 — 状態: **未着手**
##### T3150.1.1 [最優先][SDK] `pyproject.toml` サブパッケージ自動検出・wheel 梱包検証・MCP 6 ツール JSON-RPC 異常系網羅 — 状態: **未着手**
##### T3150.1.2 [中][運用] worktree `src/runtime/built/` 自動案内統一と過去変更履歴（頻出上位 25 ファイル）リグレッション監査定常化 — 状態: **未着手**

#### T3150.2 [高][UI][UX] チャット・`/decide/`・`/benchmark/`・`/models/` 品質強化とバンドル最適化 — 状態: **未着手**
##### T3150.2.1 [高][UI] `/decide/` モバイル横溢れ・COI リロード競合・`#chat` ウィンドウイング E2E 保護 — 状態: **未着手**
##### T3150.2.2 [中][UX] カタログ遅延チャンク分割・長時間稼働メモリリーク・a11y/i18n/オフライン PWA 通し検証 — 状態: **未着手**

#### T3150.3 [終盤][認定] 全 73 文書同期・台帳保守性・総合最終認定レポート作成 — 状態: **未着手**
##### T3150.3.1 [中][文書] `docs/` 全 73 文書と実装・`support_report` の乖離ゼロ監査および台帳検証強化 — 状態: **未着手**
##### T3150.3.2 [終盤][記録] 全 CI（`Deploy` + `Tests full=true`）通過確認・`docs/notes/milestones/t3150-final-certification.md` 作成・`CHANGELOG.md` 同期 — 状態: **未着手**
