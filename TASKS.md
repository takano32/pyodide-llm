# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) と [CHANGELOG.md](CHANGELOG.md) にある。


<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T3179 [高][推論][GGUF] `thinkingmachines/Inkling-2-Mini`（`inkling2_loop` ループ型 MoE アーキテクチャ）GGUF 対応とカタログ追加 — 未着手
  - [ ] T3179.1 [高][調査] `Inkling-2-Mini` GGUF メタデータ・テンソル構造と `llama.cpp` 実装仕様の調査 — 未着手
    - [ ] T3179.1.1 [高][調査] `unsloth/Inkling-2-Mini-GGUF`・`AtomicChat/Inkling-2-Mini-GGUF` の GGUF ヘッダ（`general.architecture`・`loop_config`・`sconv`・`attn_res`・`d_rel`・softcap・テンソル命名）を解析 — 未着手
    - [ ] T3179.1.2 [高][設計] `inkling2_loop` の順伝播・KV キャッシュ配置（全24層中20層が SWA 1024・4層がグローバル、中間12層の3パス実行時のキャッシュ管理）の設計メモを作成 — 未着手
  - [ ] T3179.2 [高][Python] `src/python/convert/`・`src/python/engine/` への `inkling2_loop` 変換・推論器実装 — 未着手
    - [ ] T3179.2.1 [高][Python] `inkling2_loop` の GGUF リーダ・レイアウト変換（Looped Core 6〜17層・`gate_rank: 64`・Sparse MoE 128E/top-8・Short Conv `k=4`・Attention Residuals・相対位置 `d_rel: 16`）を実装 — 未着手
    - [ ] T3179.2.2 [高][Python] Python リファレンス順伝播（3パスループ実行・`mlp_gate_softcap: 4.0`・`mlp_up_softcap: 25.0`・`route_scale: 8.0`・QK/rel L2 clip・log scaling・`final_logit_softcapping: 30.0`）とユニットテストを追加 — 未着手
  - [ ] T3179.3 [高][GPU][カタログ] WebGPU / WASM ホットパス対応と `Inkling-2-Mini-GGUF` カタログ登録 — 未着手
    - [ ] T3179.3.1 [高][GPU] WebGPU / WASM 推論パイプラインでのループ実行・SWA 1024＋グローバル4層 KV キャッシュ・MoE 実行と合成重み回帰テストを追加 — 未着手
    - [ ] T3179.3.2 [高][カタログ] `unsloth/Inkling-2-Mini-GGUF`・`AtomicChat/Inkling-2-Mini-GGUF`（IQ2/IQ3/Q4_K 等）をカタログへ登録し契約テスト・ビルド通過を確認 — 未着手
- [ ] T3180 [中][性能][KV] Fermion-KV（KV キャッシュ高圧縮アルゴリズム）のオープンソース公開追跡および WGSL/Python 移植 — 保留
  - [ ] T3180.1 [中][調査] Fermion-KV オープンソース公開状況追跡とアルゴリズム仕様解析 — 保留
    - [ ] T3180.1.1 [中][調査] Fermion-KV のリポジトリ公開・ライセンス（Apache-2.0 等）・圧縮形式（Compact / Balanced）および既存 `q8_0`/`q4_0` KV 量子化との差異を調査 — 保留
    - [ ] T3180.1.2 [中][設計] `pyodide-llm` の KV キャッシュ層（Python リファレンス＋WebGPU WGSL）への組み込み設計とメモリ/精度目標の策定 — 保留
  - [ ] T3180.2 [中][Python][GPU] Fermion-KV 互換圧縮の Python・WGSL 実装と UI/URL 配線 — 保留
    - [ ] T3180.2.1 [中][Python] Python リファレンス圧縮・伸長実装および圧縮前後の attention 出力誤差ユニットテストを追加 — 保留
    - [ ] T3180.2.2 [中][GPU] WebGPU/WGSL KV 圧縮・アテンションカーネル実装と設定 UI / `?kvQuant=` オプション配線 — 保留
  - [ ] T3180.3 [中][検証] 長文コンテキスト（32K〜131K）メモリ・精度・速度ベンチマーク — 保留
    - [ ] T3180.3.1 [中][検証] 32K〜131K 相当の KV メモリ消費量・Needle-in-a-Haystack 精度・プリフィル/デコード速度の計測と回帰テスト化 — 保留
- [ ] T3181 [中][UI][外部接続] ローカル OpenAI 互換 API（`fermion serve neutrino-2` 等）へのオプション外部接続バックエンド追加 — 未着手
  - [ ] T3181.1 [中][設計][Python] ローカル OpenAI 互換 API クライアント（`/v1/models`・`/v1/chat/completions` SSE ストリーミング）実装 — 未着手
    - [ ] T3181.1.1 [中][実装] OpenAI 互換エンドポイント向けの軽量クライアント・SSE ストリーミングパーサ・モデル一覧取得・CORS/接続エラーハンドリングを実装 — 未着手
    - [ ] T3181.1.2 [中][テスト] モック SSE レスポンスによるストリーミング生成・中断（Abort）・エラー復帰のユニットテストを追加 — 未着手
  - [ ] T3181.2 [中][UI][テスト] 設定 UI・URL パラメータ（`?apiBase=`）統合と回帰テスト — 未着手
    - [ ] T3181.2.1 [中][UI] 設定パネルおよび `?apiBase=` URL パラメータからローカル OpenAI 互換サーバを選択・接続できる UI を追加（既定のブラウザ単体完結動作には影響させない） — 未着手
    - [ ] T3181.2.2 [中][テスト] UI 契約テストおよび既存チャット機能（履歴・分岐・Markdown 描画）との整合確認 — 未着手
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
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消・Python 優先方針の徹底）」→「高（実機安定化・WebGPU 性能）」→「中（推論基盤・軽量化・CI）」→「低（型安全・UX・整理）」→「終盤（Python 正本化・TS 縮退・最終整理）」の順で進める。

### T3179 [高][推論][GGUF] `thinkingmachines/Inkling-2-Mini`（`inkling2_loop` ループ型 MoE アーキテクチャ）GGUF 対応とカタログ追加 — 状態: **未着手**
- 背景: `FermionResearch/Neutrino-2` 本体（4.8 GB）は独自バイナリ形式（`.weights`）のため直接対応不可だが、元モデル `thinkingmachines/Inkling-2-Mini`（Apache-2.0・26.4B / 3.4B active・24層のうち中間12層を3パス実行）は `unsloth/Inkling-2-Mini-GGUF`・`AtomicChat/Inkling-2-Mini-GGUF`（IQ2 等あり）として GGUF 公開済み。`src/python/convert/gguf_tokenizer.py` には `"inkling2": "gpt4o"` のトークナイザ定義のみ存在し推論器は未実装のため `inkling2_loop` 推論対応とカタログ追加を行う。

#### T3179.1 [高][調査] `Inkling-2-Mini` GGUF メタデータ・テンソル構造と `llama.cpp` 実装仕様の調査 — 状態: **未着手**
##### T3179.1.1 [高][調査] `unsloth/Inkling-2-Mini-GGUF`・`AtomicChat/Inkling-2-Mini-GGUF` の GGUF ヘッダ（`general.architecture`・`loop_config`・`sconv`・`attn_res`・`d_rel`・softcap・テンソル命名）を解析 — 状態: **未着手**
##### T3179.1.2 [高][設計] `inkling2_loop` の順伝播・KV キャッシュ配置（全24層中20層が SWA 1024・4層がグローバル、中間12層の3パス実行時のキャッシュ管理）の設計メモを作成 — 状態: **未着手**

#### T3179.2 [高][Python] `src/python/convert/`・`src/python/engine/` への `inkling2_loop` 変換・推論器実装 — 状態: **未着手**
##### T3179.2.1 [高][Python] `inkling2_loop` の GGUF リーダ・レイアウト変換（Looped Core 6〜17層・`gate_rank: 64`・Sparse MoE 128E/top-8・Short Conv `k=4`・Attention Residuals・相対位置 `d_rel: 16`）を実装 — 状態: **未着手**
##### T3179.2.2 [高][Python] Python リファレンス順伝播（3パスループ実行・`mlp_gate_softcap: 4.0`・`mlp_up_softcap: 25.0`・`route_scale: 8.0`・QK/rel L2 clip・log scaling・`final_logit_softcapping: 30.0`）とユニットテストを追加 — 状態: **未着手**

#### T3179.3 [高][GPU][カタログ] WebGPU / WASM ホットパス対応と `Inkling-2-Mini-GGUF` カタログ登録 — 状態: **未着手**
##### T3179.3.1 [高][GPU] WebGPU / WASM 推論パイプラインでのループ実行・SWA 1024＋グローバル4層 KV キャッシュ・MoE 実行と合成重み回帰テストを追加 — 状態: **未着手**
##### T3179.3.2 [高][カタログ] `unsloth/Inkling-2-Mini-GGUF`・`AtomicChat/Inkling-2-Mini-GGUF`（IQ2/IQ3/Q4_K 等）をカタログへ登録し契約テスト・ビルド通過を確認 — 状態: **未着手**

### T3180 [中][性能][KV] Fermion-KV（KV キャッシュ高圧縮アルゴリズム）のオープンソース公開追跡および WGSL/Python 移植 — 状態: **保留（2026-12-24、ソース公開待ち）**
- 背景: `FermionResearch/Neutrino-2` と同時発表された Fermion-KV は 131K コンテキストの KV キャッシュを 4.48 GB（FP16）から 0.85 GB（Compact）/ 1.01 GB（Balanced）へ約 5 分の 1 に圧縮するが、現時点ではコンパイル済みバイナリ配布のみでソースコードは後日オープンソース公開予定とされている。
- 再開の条件: `FermionResearch` から Fermion-KV のオープンソース実装またはアルゴリズム仕様が公開されたとき。

#### T3180.1 [中][調査] Fermion-KV オープンソース公開状況追跡とアルゴリズム仕様解析 — 状態: **保留**
##### T3180.1.1 [中][調査] Fermion-KV のリポジトリ公開・ライセンス（Apache-2.0 等）・圧縮形式（Compact / Balanced）および既存 `q8_0`/`q4_0` KV 量子化との差異を調査 — 状態: **保留**
##### T3180.1.2 [中][設計] `pyodide-llm` の KV キャッシュ層（Python リファレンス＋WebGPU WGSL）への組み込み設計とメモリ/精度目標の策定 — 状態: **保留**

#### T3180.2 [中][Python][GPU] Fermion-KV 互換圧縮の Python・WGSL 実装と UI/URL 配線 — 状態: **保留**
##### T3180.2.1 [中][Python] Python リファレンス圧縮・伸長実装および圧縮前後の attention 出力誤差ユニットテストを追加 — 状態: **保留**
##### T3180.2.2 [中][GPU] WebGPU/WGSL KV 圧縮・アテンションカーネル実装と設定 UI / `?kvQuant=` オプション配線 — 状態: **保留**

#### T3180.3 [中][検証] 長文コンテキスト（32K〜131K）メモリ・精度・速度ベンチマーク — 状態: **保留**
##### T3180.3.1 [中][検証] 32K〜131K 相当の KV メモリ消費量・Needle-in-a-Haystack 精度・プリフィル/デコード速度の計測と回帰テスト化 — 状態: **保留**

### T3181 [中][UI][外部接続] ローカル OpenAI 互換 API（`fermion serve neutrino-2` 等）へのオプション外部接続バックエンド追加 — 状態: **未着手**
- 背景: `fermion serve neutrino-2` 等のローカル OpenAI 互換 API サーバを手元で動かしている環境では、ブラウザ内推論だけでなく OpenAI 互換エンドポイントへそのまま接続できると Neutrino-2 等の独自バイナリ系モデルも同一チャット UI から利用できる。

#### T3181.1 [中][設計][Python] ローカル OpenAI 互換 API クライアント（`/v1/models`・`/v1/chat/completions` SSE ストリーミング）実装 — 状態: **未着手**
##### T3181.1.1 [中][実装] OpenAI 互換エンドポイント向けの軽量クライアント・SSE ストリーミングパーサ・モデル一覧取得・CORS/接続エラーハンドリングを実装 — 状態: **未着手**
##### T3181.1.2 [中][テスト] モック SSE レスポンスによるストリーミング生成・中断（Abort）・エラー復帰のユニットテストを追加 — 状態: **未着手**

#### T3181.2 [中][UI][テスト] 設定 UI・URL パラメータ（`?apiBase=`）統合と回帰テスト — 状態: **未着手**
##### T3181.2.1 [中][UI] 設定パネルおよび `?apiBase=` URL パラメータからローカル OpenAI 互換サーバを選択・接続できる UI を追加（既定のブラウザ単体完結動作には影響させない） — 状態: **未着手**
##### T3181.2.2 [中][テスト] UI 契約テストおよび既存チャット機能（履歴・分岐・Markdown 描画）との整合確認 — 状態: **未着手**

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
