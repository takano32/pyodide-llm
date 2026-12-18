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
- [ ] T3148 [最優先][CI][性能] `deploy.yml` / `tests.yml` CI 高速化・キャッシュ最適化・フレーク根絶 — 未着手
  - [ ] T3148.1 [最優先][CI] `deploy.yml` ウォームキャッシュビルド 506s → 240s 未満短縮 — 未着手
    - [ ] T3148.1.1 [最優先][CI] pytest・`page_modules`・`smoke.ts` の実行時間ボトルネック計測と並列度最適化 — 未着手
    - [ ] T3148.1.2 [高][CI] `deploy.yml` と `tests.yml` のキャッシュキー統一（`models-v3`・`kernels`・`pip`・`npm`）によるコールドスタート短縮 — 未着手
  - [ ] T3148.2 [最優先][CI] `tests.yml` シャード平準化と `sdk-wheel-smoke` 隔離恒久化 — 未着手
    - [ ] T3148.2.1 [高][CI] `format_check` 4 シャードの推定コスト基準バランシングとタイムアウト余裕確保 — 未着手
    - [ ] T3148.2.2 [最優先][CI] `sdk-wheel-smoke` の隔離 venv Python 解決と CLI/MCP/API スモーク安定化 — 未着手
  - [ ] T3148.3 [高][テスト] 全 1,769 テストの高速化・フレーク排除・Python 3.14+/Node 26+ 警告ゼロ化 — 未着手
    - [ ] T3148.3.1 [高][テスト] 決定論シード・一時ディレクトリ隔離・ポート競合排除によるフレーク根絶 — 未着手
    - [ ] T3148.3.2 [中][テスト] 実行時間上位テストの高速化・ミューテーション/境界ケース補強・非推奨警告ゼロ化 — 未着手
- [ ] T3149 [最優先][契約] Python ↔ TypeScript 契約ドリフト根絶と自動同期ゲート化 — 未着手
  - [ ] T3149.1 [最優先][契約] `layout_defs.py` ↔ `form.ts` / `plan.ts` 単一ソース化 — 未着手
    - [ ] T3149.1.1 [最優先][契約] `src/python/engine/layout_defs.py` から `src/runtime/contracts/form.ts`（`Arch` ユニオン）および `plan-keys-more.ts` を自動検証・同期化 — 未着手
    - [ ] T3149.1.2 [最優先][ランタイム] `src/runtime/forward/ffn.ts` の `!isGateAct(plan.activation)` 分岐と全 Norm×活性化組合せの WASM/GPU パリティ網羅 — 未着手
  - [ ] T3149.2 [最優先][GPU] `device-key-check.ts`・`shaders-catalogue-check.ts` の自動同期化 — 未着手
    - [ ] T3149.2.1 [最優先][GPU] `src/runtime/gpu/extensions.ts`・`moe.ts`・`wgsl-bundle.ts` からの `compiled` キー・シェーダー一覧静的抽出 — 未着手
    - [ ] T3149.2.2 [高][GPU] シェーダー追加時の手作業同期漏れを CI で即検出する契約テスト整備 — 未着手
  - [ ] T3149.3 [最優先][ワーカー] 変換フェッチ契約とリビジョン検証の自動同期 — 未着手
    - [ ] T3149.3.1 [最優先][ワーカー] `tests/worker/worker-fetches-check.ts` と `tests/fixtures/conversion-*.json` の 1 コマンド再生成・差分検査化 — 未着手
    - [ ] T3149.3.2 [高][ワーカー] `src/runtime/worker/convert.ts` の `isPinnedRevision`（40 桁 SHA・短縮ハッシュ・タグ・不正値）境界テスト拡充 — 未着手
- [ ] T3150 [最優先][量子化] 全 34 格納・量子化データ型（`SOURCES`）の 64/32-bit パリティ・カーネル・数値安全網羅 — 未着手
  - [ ] T3150.1 [最優先][量子化] `superblocks.json` 自動網羅ゲートと Pyodide 32-bit NumPy 一致保証 — 未着手
    - [ ] T3150.1.1 [最優先][量子化] `llama2_convert.SOURCES` 全 34 型と `tests/fixtures/superblocks.json` の網羅一致を pytest で即時検証 — 未着手
    - [ ] T3150.1.2 [高][堅牢性] 全 34 型の NaN/±Inf/subnormal/±0/切り詰めブロック拒否・任意チャンクストリーム一致テスト — 未着手
  - [ ] T3150.2 [高][WASM] WASM SIMD / Relaxed SIMD / Wasm64 逆量子化カーネル最適化 — 未着手
    - [ ] T3150.2.1 [高][WASM] 端数ブロック長・Relaxed SIMD FMA 精度境界・4 GiB 超オフセットのビット一致検証 — 未着手
    - [ ] T3150.2.2 [中][性能] int8/int6/ternary/binary/K-quant/I-quant/MXFP4 の変換スループット・再量子化精度（RMSE/PPL）評価 — 未着手
  - [ ] T3150.3 [高][GPU] WebGPU WGSL 逆量子化シェーダーのクロスバックエンドパリティ — 未着手
    - [ ] T3150.3.1 [高][GPU] Dawn・Metal・Direct3D（0 方向丸め）・Vulkan での f16/f32 出力パリティと NaN/Inf 伝播検証 — 未着手
    - [ ] T3150.3.2 [低][文書] `docs/notes/adding/gguf-sources-tokenizers.md`・`docs/quantization-guide.md` の仕様同期 — 未着手
- [ ] T3151 [最優先][カタログ][変換] 全 2,121 カタログモデル・`format_check.py`・トークナイザの自動整合基盤 — 未着手
  - [ ] T3151.1 [最優先][変換] `format_check.py` の `UNCONVERTIBLE`・BOS/テンプレート・特殊トークン自動ドリフト検出 — 未着手
    - [ ] T3151.1.1 [最優先][変換] `format_check.py`・`test_format_check.py`・`test_t3142_catalog_audit.py` の `UNCONVERTIBLE` 定義一元化 — 未着手
    - [ ] T3151.1.2 [最優先][カタログ] `catalog/models.json`・`catalog/generated/recipes.json` の `<think>`/`</think>`・BOS/EOS・ライセンス表記自動差分監査 — 未着手
  - [ ] T3151.2 [最優先][トークナイザ] プリトークナイザ正規表現レジストリ化と往復境界テスト — 未着手
    - [ ] T3151.2.1 [最優先][トークナイザ] `src/python/convert/tokenizer.py` のプリトークナイザ宣言的レジストリ化と `cut` KeyError 恒久防止 — 未着手
    - [ ] T3151.2.2 [中][トークナイザ] 全 2,121 モデル対象の UTF-8 サロゲートペア・絵文字・複数停止トークン・Jinja テンプレート展開検証 — 未着手
  - [ ] T3151.3 [高][変換] ストリーム変換・分割 Safetensors レジューム・GGUF 検証強化 — 未着手
    - [ ] T3151.3.1 [高][変換] 分割 Safetensors 中断再開（`shard_ahead`/`total_ahead`・50% 復旧）境界テスト拡充 — 未着手
    - [ ] T3151.3.2 [高][変換] GGUF 変換時の MLA `head_dim`・Pure-MoE・YaRN `rope_scaling` 整合バリデーションの全ファミリー横展開 — 未着手
- [ ] T3152 [最優先][エンジン][ファミリー] 全 178 モデルファミリーの推論パリティ・活性化・長文安定性網羅 — 未着手
  - [ ] T3152.1 [最優先][エンジン] 活性化関数・Norm・NoPE の数値安全と `smoke/kernels.ts` パリティ統一 — 未着手
    - [ ] T3152.1.1 [最優先][エンジン] `classic_ops.py` 全活性化（`silu`/`gelu`/`gelu_erf`/`relu2`/`xielu`）の有限値/オーバーフロー検証と `smoke/kernels.ts` 境界仕様統一 — 未着手
    - [ ] T3152.1.2 [高][エンジン] NoPE / SSM（`mamba`/`mamba2`/`falcon_mamba` 等）の `rope_tables` 空リスト保証と状態保持検証 — 未着手
  - [ ] T3152.2 [高][ファミリー] 全 178 ファミリーのアーキテクチャ・量子化・長文ドリフト検証 — 未着手
    - [ ] T3152.2.1 [高][エンジン] RoPE（linear/dynamic/yarn/llama3）・GQA/MQA/MLA・Sliding/共有 KV・MoE ルーティングの NumPy vs WASM 4K/8K パリティ — 未着手
    - [ ] T3152.2.2 [中][ファミリー] 合成極小モデルフィクスチャによる全 178 ファミリーの変換（Safetensors/GGUF/bnb/AWQ/GPTQ/MLX）＋推論スモーク網羅 — 未着手
  - [ ] T3152.3 [中][機能] 生成制御・RAG・マルチモーダル・翻訳・KV スナップショット横断検証 — 未着手
    - [ ] T3152.3.1 [中][機能] JSON Schema/文法制約・ツール呼出・DRY/XTC/Min-P 決定論・RAG ハイブリッド検索のモデル横断テスト — 未着手
    - [ ] T3152.3.2 [中][機能] Vision/Audio/Video 入力・翻訳（チャンク分割/用語集）・KV スナップショット保存復元の統合検証 — 未着手
- [ ] T3153 [高][WebGPU][WASM] WebGPU 適合・ティアダウン安全性・Wasm64 メモリ制御強化 — 未着手
  - [ ] T3153.1 [高][WebGPU] WebKit/Safari・Chrome・Firefox クロスブラウザ WebGPU 安定化 — 未着手
    - [ ] T3153.1.1 [高][WebGPU] WebKit `GPUDevice` `uncapturederror`・パイプラインエラー・スコープ解放の Playwright WebKit 自動回帰ゲート化 — 未着手
    - [ ] T3153.1.2 [高][WebGPU] WebGPU 適合判定（`gpuFit`/`gpuUnfit`）・シェーダーコンパイル遅延・GPU→CPU 自動フォールバック一致検証 — 未着手
    - [ ] T3153.1.3 [中][WebGPU] `timestamp-query` 非対応端末でのステージ別計測フォールバック精度改善 — 未着手
  - [ ] T3153.2 [高][WASM] Wasm64 4 GiB 超メモリ制御・スレッド探索・OPFS 競合耐性 — 未着手
    - [ ] T3153.2.1 [高][WASM] Wasm64 OS RAM 圧迫警告閾値と `/decide/`・モデルローダーの自動 int6 推奨連携 — 未着手
    - [ ] T3153.2.2 [中][ワーカー] CPU ソフトウェアスレッド数自動探索（1/2/4/8）・`Atomics.wait` デッドロック回復・並列タブ OPFS ロック競合検証 — 未着手
- [ ] T3154 [最優先][型検査][静的解析] 全 791 ソース/カーネル/スクリプト/ワークフローの型厳格化・堅牢性・性能監査 — 未着手
  - [ ] T3154.1 [最優先][型検査] Python 3.14+ `pyright` strict / `ruff` / `tsc` no-any / `biome` ゼロドリフト維持 — 未着手
    - [ ] T3154.1.1 [最優先][型検査] `src/python/`（204 件）・`src/pyodide_llm/`（11 件）の `pyright` strict 絞り込み共通型整備と PEP 649/765 互換維持 — 未着手
    - [ ] T3154.1.2 [高][型検査] `src/runtime/`（232 件）・`src/` UI（159 件）・`kernels/`（34 件）の `tsc` / `biome` / Node 26+ strip-types 厳格適合 — 未着手
  - [ ] T3154.2 [高][堅牢性] バッファ安全性・キャンセル制御・セキュリティ監査 — 未着手
    - [ ] T3154.2.1 [高][メモリ] TypedArray detach・Pyodide バッファ安全性・`AbortSignal` キャンセル伝播・Worker RPC 再起動耐性の全モジュール監査 — 未着手
    - [ ] T3154.2.2 [高][セキュリティ] 厳格 CSP（`csp-check.ts`）・XSS/入力サニタイズ・COOP/COEP（`public/coi.js`・`Dockerfile`）のクロスブラウザ監査 — 未着手
  - [ ] T3154.3 [中][性能] ホットパス最適化・メモリリーク・バンドル予算管理 — 未着手
    - [ ] T3154.3.1 [高][性能] 2,121 モデル対応後のカタログ遅延チャンク分割と `bundle-budget-check.ts` 初期転送量削減 — 未着手
    - [ ] T3154.3.2 [中][安定性] 連続 20〜100 ターン会話メモリリーク・Worker 再起動・タブ切替耐久性検証 — 未着手
- [ ] T3155 [高][SDK][運用] Pure-Python SDK（`pyodide_llm`）・MCP・worktree DX 強化 — 未着手
  - [ ] T3155.1 [最優先][SDK] wheel 梱包自動化と API/CLI/MCP 異常系網羅 — 未着手
    - [ ] T3155.1.1 [最優先][SDK] `pyproject.toml` のサブパッケージ自動検出化と wheel 内容・インポート網羅アサーションテスト追加 — 未着手
    - [ ] T3155.1.2 [高][SDK] MCP 6 ツール（`generate`/`translate`/`embed`/`decide`/`rerank`/`seq2seq`）の JSON-RPC 異常系・キャンセル・オフラインエラー構造化テスト — 未着手
  - [ ] T3155.2 [中][運用] worktree DX と履歴リグレッション監査の定常化 — 未着手
    - [ ] T3155.2.1 [中][運用] worktree 初回チェックアウト時の `src/runtime/built/` 未生成自動ビルドまたは案内ヘルパー統一 — 未着手
    - [ ] T3155.2.2 [中][品質] 過去変更履歴（頻出上位 25 ファイル・Revert パターン）の自動リグレッション監査スクリプト定常化 — 未着手
- [ ] T3156 [高][UI][UX] チャット・`/decide/`・`/benchmark/`・`/models/` のモバイル・a11y・i18n 品質強化 — 未着手
  - [ ] T3156.1 [高][UI] モバイル狭小幅・ウィンドウイング・COI リロード回帰保護 — 未着手
    - [ ] T3156.1.1 [高][UI] `/decide/` CSS Grid `<select>` 横溢れ防止と COI リロード競合解消のマルチビューポート（320/375/412/768px）自動検証 — 未着手
    - [ ] T3156.1.2 [高][UI] `#chat` ウィンドウイング時のスクロール保持・DOM ID 整合・音声/添付/分岐バー共存の E2E 保護 — 未着手
  - [ ] T3156.2 [中][UX] アクセシビリティ・テーマ・日英 i18n・オフライン PWA 整備 — 未着手
    - [ ] T3156.2.1 [中][UX] 全ページのキーボード操作・ARIA・ライト/ダーク/高コントラスト視認性・日英表記（2,121 モデル名/ライセンス/サイズ）同期監査 — 未着手
    - [ ] T3156.2.2 [中][PWA] オフライン PWA 遷移・Service Worker 更新・回線断リカバリの通し検証 — 未着手
- [ ] T3157 [中][台帳][文書] タスク台帳運用・全 73 ドキュメント同期・マイルストーン総合認定 — 未着手
  - [ ] T3157.1 [中][台帳] `tests/ledger.py`・`task-ledger-check.ts` 保守性と全 73 非タスク文書同期 — 未着手
    - [ ] T3157.1.1 [中][文書] `docs/` 全 73 文書（`adding/`・`learned/`・各種ガイド）と現行実装・`support_report` の乖離ゼロ監査 — 未着手
    - [ ] T3157.1.2 [中][台帳] `tests/ledger.py`・`task-ledger-check.ts` の構造検証強化と `CHANGELOG.md` 同期ルール定着 — 未着手
  - [ ] T3157.2 [終盤][マイルストーン] `T3148`〜`T3157` 総合統合検証・全 CI 通過・認定レポート作成 — 未着手
    - [ ] T3157.2.1 [終盤][検証] 全契約・単体・スモーク・フル CI・クロスプラットフォーム結果の統合監査 — 未着手
    - [ ] T3157.2.2 [終盤][記録] 認定レポートを `docs/notes/milestones/t3157-final-certification.md` へ記録し `CHANGELOG.md` を同期 — 未着手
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

### T3148 [最優先][CI][性能] `deploy.yml` / `tests.yml` CI 高速化・キャッシュ最適化・フレーク根絶 — 状態: **未着手**
- 概要: 過去履歴でボトルネック化したウォームビルド 506s 問題・シャード偏り・venv 混線・テストフレークを解消する。

#### T3148.1 [最優先][CI] `deploy.yml` ウォームキャッシュビルド 506s → 240s 未満短縮 — 状態: **未着手**
##### T3148.1.1 [最優先][CI] pytest・`page_modules`・`smoke.ts` の実行時間ボトルネック計測と並列度最適化 — 状態: **未着手**
##### T3148.1.2 [高][CI] `deploy.yml` と `tests.yml` のキャッシュキー統一（`models-v3`・`kernels`・`pip`・`npm`）によるコールドスタート短縮 — 状態: **未着手**

#### T3148.2 [最優先][CI] `tests.yml` シャード平準化と `sdk-wheel-smoke` 隔離恒久化 — 状態: **未着手**
##### T3148.2.1 [高][CI] `format_check` 4 シャードの推定コスト基準バランシングとタイムアウト余裕確保 — 状態: **未着手**
##### T3148.2.2 [最優先][CI] `sdk-wheel-smoke` の隔離 venv Python 解決と CLI/MCP/API スモーク安定化 — 状態: **未着手**

#### T3148.3 [高][テスト] 全 1,769 テストの高速化・フレーク排除・Python 3.14+/Node 26+ 警告ゼロ化 — 状態: **未着手**
##### T3148.3.1 [高][テスト] 決定論シード・一時ディレクトリ隔離・ポート競合排除によるフレーク根絶 — 状態: **未着手**
##### T3148.3.2 [中][テスト] 実行時間上位テストの高速化・ミューテーション/境界ケース補強・非推奨警告ゼロ化 — 状態: **未着手**

### T3149 [最優先][契約] Python ↔ TypeScript 契約ドリフト根絶と自動同期ゲート化 — 状態: **未着手**
- 概要: 過去 500 コミットで頻発した `form.ts`・`plan.ts`・`device-key-check.ts`・`worker-fetches-check.ts` の手動同期漏れを自動検証化する。

#### T3149.1 [最優先][契約] `layout_defs.py` ↔ `form.ts` / `plan.ts` 単一ソース化 — 状態: **未着手**
##### T3149.1.1 [最優先][契約] `src/python/engine/layout_defs.py` から `src/runtime/contracts/form.ts`（`Arch` ユニオン）および `plan-keys-more.ts` を自動検証・同期化 — 状態: **未着手**
##### T3149.1.2 [最優先][ランタイム] `src/runtime/forward/ffn.ts` の `!isGateAct(plan.activation)` 分岐と全 Norm×活性化組合せの WASM/GPU パリティ網羅 — 状態: **未着手**

#### T3149.2 [最優先][GPU] `device-key-check.ts`・`shaders-catalogue-check.ts` の自動同期化 — 状態: **未着手**
##### T3149.2.1 [最優先][GPU] `src/runtime/gpu/extensions.ts`・`moe.ts`・`wgsl-bundle.ts` からの `compiled` キー・シェーダー一覧静的抽出 — 状態: **未着手**
##### T3149.2.2 [高][GPU] シェーダー追加時の手作業同期漏れを CI で即検出する契約テスト整備 — 状態: **未着手**

#### T3149.3 [最優先][ワーカー] 変換フェッチ契約とリビジョン検証の自動同期 — 状態: **未着手**
##### T3149.3.1 [最優先][ワーカー] `tests/worker/worker-fetches-check.ts` と `tests/fixtures/conversion-*.json` の 1 コマンド再生成・差分検査化 — 状態: **未着手**
##### T3149.3.2 [高][ワーカー] `src/runtime/worker/convert.ts` の `isPinnedRevision`（40 桁 SHA・短縮ハッシュ・タグ・不正値）境界テスト拡充 — 状態: **未着手**

### T3150 [最優先][量子化] 全 34 格納・量子化データ型（`SOURCES`）の 64/32-bit パリティ・カーネル・数値安全網羅 — 状態: **未着手**
- 概要: `llama2_convert.SOURCES` 全 34 型について Pyodide 32-bit NumPy 一致・WASM SIMD・WebGPU 逆量子化・境界安全性を体系的に保証する。

#### T3150.1 [最優先][量子化] `superblocks.json` 自動網羅ゲートと Pyodide 32-bit NumPy 一致保証 — 状態: **未着手**
##### T3150.1.1 [最優先][量子化] `llama2_convert.SOURCES` 全 34 型と `tests/fixtures/superblocks.json` の網羅一致を pytest で即時検証 — 状態: **未着手**
##### T3150.1.2 [高][堅牢性] 全 34 型の NaN/±Inf/subnormal/±0/切り詰めブロック拒否・任意チャンクストリーム一致テスト — 状態: **未着手**

#### T3150.2 [高][WASM] WASM SIMD / Relaxed SIMD / Wasm64 逆量子化カーネル最適化 — 状態: **未着手**
##### T3150.2.1 [高][WASM] 端数ブロック長・Relaxed SIMD FMA 精度境界・4 GiB 超オフセットのビット一致検証 — 状態: **未着手**
##### T3150.2.2 [中][性能] int8/int6/ternary/binary/K-quant/I-quant/MXFP4 の変換スループット・再量子化精度（RMSE/PPL）評価 — 状態: **未着手**

#### T3150.3 [高][GPU] WebGPU WGSL 逆量子化シェーダーのクロスバックエンドパリティ — 状態: **未着手**
##### T3150.3.1 [高][GPU] Dawn・Metal・Direct3D（0 方向丸め）・Vulkan での f16/f32 出力パリティと NaN/Inf 伝播検証 — 状態: **未着手**
##### T3150.3.2 [低][文書] `docs/notes/adding/gguf-sources-tokenizers.md`・`docs/quantization-guide.md` の仕様同期 — 状態: **未着手**

### T3151 [最優先][カタログ][変換] 全 2,121 カタログモデル・`format_check.py`・トークナイザの自動整合基盤 — 状態: **未着手**
- 概要: 過去最多変更（20 回）の `format_check.py`・`catalog/models.json`・プリトークナイザ正規表現のドリフトを構造的に解消する。

#### T3151.1 [最優先][変換] `format_check.py` の `UNCONVERTIBLE`・BOS/テンプレート・特殊トークン自動ドリフト検出 — 状態: **未着手**
##### T3151.1.1 [最優先][変換] `format_check.py`・`test_format_check.py`・`test_t3142_catalog_audit.py` の `UNCONVERTIBLE` 定義一元化 — 状態: **未着手**
##### T3151.1.2 [最優先][カタログ] `catalog/models.json`・`catalog/generated/recipes.json` の `<think>`/`</think>`・BOS/EOS・ライセンス表記自動差分監査 — 状態: **未着手**

#### T3151.2 [最優先][トークナイザ] プリトークナイザ正規表現レジストリ化と往復境界テスト — 状態: **未着手**
##### T3151.2.1 [最優先][トークナイザ] `src/python/convert/tokenizer.py` のプリトークナイザ宣言的レジストリ化と `cut` KeyError 恒久防止 — 状態: **未着手**
##### T3151.2.2 [中][トークナイザ] 全 2,121 モデル対象の UTF-8 サロゲートペア・絵文字・複数停止トークン・Jinja テンプレート展開検証 — 状態: **未着手**

#### T3151.3 [高][変換] ストリーム変換・分割 Safetensors レジューム・GGUF 検証強化 — 状態: **未着手**
##### T3151.3.1 [高][変換] 分割 Safetensors 中断再開（`shard_ahead`/`total_ahead`・50% 復旧）境界テスト拡充 — 状態: **未着手**
##### T3151.3.2 [高][変換] GGUF 変換時の MLA `head_dim`・Pure-MoE・YaRN `rope_scaling` 整合バリデーションの全ファミリー横展開 — 状態: **未着手**

### T3152 [最優先][エンジン][ファミリー] 全 178 モデルファミリーの推論パリティ・活性化・長文安定性網羅 — 状態: **未着手**
- 概要: 全 178 ファミリー（`_FAMILY_CATEGORY_MAP`）について活性化安全検証・長文ドリフト・量子化・応用機能を一括で保護する。

#### T3152.1 [最優先][エンジン] 活性化関数・Norm・NoPE の数値安全と `smoke/kernels.ts` パリティ統一 — 状態: **未着手**
##### T3152.1.1 [最優先][エンジン] `classic_ops.py` 全活性化（`silu`/`gelu`/`gelu_erf`/`relu2`/`xielu`）の有限値/オーバーフロー検証と `smoke/kernels.ts` 境界仕様統一 — 状態: **未着手**
##### T3152.1.2 [高][エンジン] NoPE / SSM（`mamba`/`mamba2`/`falcon_mamba` 等）の `rope_tables` 空リスト保証と状態保持検証 — 状態: **未着手**

#### T3152.2 [高][ファミリー] 全 178 ファミリーのアーキテクチャ・量子化・長文ドリフト検証 — 状態: **未着手**
##### T3152.2.1 [高][エンジン] RoPE（linear/dynamic/yarn/llama3）・GQA/MQA/MLA・Sliding/共有 KV・MoE ルーティングの NumPy vs WASM 4K/8K パリティ — 状態: **未着手**
##### T3152.2.2 [中][ファミリー] 合成極小モデルフィクスチャによる全 178 ファミリーの変換（Safetensors/GGUF/bnb/AWQ/GPTQ/MLX）＋推論スモーク網羅 — 状態: **未着手**

#### T3152.3 [中][機能] 生成制御・RAG・マルチモーダル・翻訳・KV スナップショット横断検証 — 状態: **未着手**
##### T3152.3.1 [中][機能] JSON Schema/文法制約・ツール呼出・DRY/XTC/Min-P 決定論・RAG ハイブリッド検索のモデル横断テスト — 状態: **未着手**
##### T3152.3.2 [中][機能] Vision/Audio/Video 入力・翻訳（チャンク分割/用語集）・KV スナップショット保存復元の統合検証 — 状態: **未着手**

### T3153 [高][WebGPU][WASM] WebGPU 適合・ティアダウン安全性・Wasm64 メモリ制御強化 — 状態: **未着手**
- 概要: ブラウザ間 WebGPU 挙動差の吸収と Wasm64 大規模モデル実行時のメモリ・OPFS 制御を強化する。

#### T3153.1 [高][WebGPU] WebKit/Safari・Chrome・Firefox クロスブラウザ WebGPU 安定化 — 状態: **未着手**
##### T3153.1.1 [高][WebGPU] WebKit `GPUDevice` `uncapturederror`・パイプラインエラー・スコープ解放の Playwright WebKit 自動回帰ゲート化 — 状態: **未着手**
##### T3153.1.2 [高][WebGPU] WebGPU 適合判定（`gpuFit`/`gpuUnfit`）・シェーダーコンパイル遅延・GPU→CPU 自動フォールバック一致検証 — 状態: **未着手**
##### T3153.1.3 [中][WebGPU] `timestamp-query` 非対応端末でのステージ別計測フォールバック精度改善 — 状態: **未着手**

#### T3153.2 [高][WASM] Wasm64 4 GiB 超メモリ制御・スレッド探索・OPFS 競合耐性 — 状態: **未着手**
##### T3153.2.1 [高][WASM] Wasm64 OS RAM 圧迫警告閾値と `/decide/`・モデルローダーの自動 int6 推奨連携 — 状態: **未着手**
##### T3153.2.2 [中][ワーカー] CPU ソフトウェアスレッド数自動探索（1/2/4/8）・`Atomics.wait` デッドロック回復・並列タブ OPFS ロック競合検証 — 状態: **未着手**

### T3154 [最優先][型検査][静的解析] 全 791 ソース/カーネル/スクリプト/ワークフローの型厳格化・堅牢性・性能監査 — 状態: **未着手**
- 概要: 全ソースファイル横断で型・Lint・バッファ安全性・CSP/COI・バンドル予算・長時間稼働耐久性を維持する。

#### T3154.1 [最優先][型検査] Python 3.14+ `pyright` strict / `ruff` / `tsc` no-any / `biome` ゼロドリフト維持 — 状態: **未着手**
##### T3154.1.1 [最優先][型検査] `src/python/`（204 件）・`src/pyodide_llm/`（11 件）の `pyright` strict 絞り込み共通型整備と PEP 649/765 互換維持 — 状態: **未着手**
##### T3154.1.2 [高][型検査] `src/runtime/`（232 件）・`src/` UI（159 件）・`kernels/`（34 件）の `tsc` / `biome` / Node 26+ strip-types 厳格適合 — 状態: **未着手**

#### T3154.2 [高][堅牢性] バッファ安全性・キャンセル制御・セキュリティ監査 — 状態: **未着手**
##### T3154.2.1 [高][メモリ] TypedArray detach・Pyodide バッファ安全性・`AbortSignal` キャンセル伝播・Worker RPC 再起動耐性の全モジュール監査 — 状態: **未着手**
##### T3154.2.2 [高][セキュリティ] 厳格 CSP（`csp-check.ts`）・XSS/入力サニタイズ・COOP/COEP（`public/coi.js`・`Dockerfile`）のクロスブラウザ監査 — 状態: **未着手**

#### T3154.3 [中][性能] ホットパス最適化・メモリリーク・バンドル予算管理 — 状態: **未着手**
##### T3154.3.1 [高][性能] 2,121 モデル対応後のカタログ遅延チャンク分割と `bundle-budget-check.ts` 初期転送量削減 — 状態: **未着手**
##### T3154.3.2 [中][安定性] 連続 20〜100 ターン会話メモリリーク・Worker 再起動・タブ切替耐久性検証 — 状態: **未着手**

### T3155 [高][SDK][運用] Pure-Python SDK（`pyodide_llm`）・MCP・worktree DX 強化 — 状態: **未着手**
- 概要: SDK 配布品質・MCP 異常系耐性・開発者ワークフローと履歴回帰監査を自動化する。

#### T3155.1 [最優先][SDK] wheel 梱包自動化と API/CLI/MCP 異常系網羅 — 状態: **未着手**
##### T3155.1.1 [最優先][SDK] `pyproject.toml` のサブパッケージ自動検出化と wheel 内容・インポート網羅アサーションテスト追加 — 状態: **未着手**
##### T3155.1.2 [高][SDK] MCP 6 ツール（`generate`/`translate`/`embed`/`decide`/`rerank`/`seq2seq`）の JSON-RPC 異常系・キャンセル・オフラインエラー構造化テスト — 状態: **未着手**

#### T3155.2 [中][運用] worktree DX と履歴リグレッション監査の定常化 — 状態: **未着手**
##### T3155.2.1 [中][運用] worktree 初回チェックアウト時の `src/runtime/built/` 未生成自動ビルドまたは案内ヘルパー統一 — 状態: **未着手**
##### T3155.2.2 [中][品質] 過去変更履歴（頻出上位 25 ファイル・Revert パターン）の自動リグレッション監査スクリプト定常化 — 状態: **未着手**

### T3156 [高][UI][UX] チャット・`/decide/`・`/benchmark/`・`/models/` のモバイル・a11y・i18n 品質強化 — 状態: **未着手**
- 概要: 狭小モバイル・ウィンドウイング・アクセシビリティ・日英表示・オフライン PWA の回帰を自動検証で保護する。

#### T3156.1 [高][UI] モバイル狭小幅・ウィンドウイング・COI リロード回帰保護 — 状態: **未着手**
##### T3156.1.1 [高][UI] `/decide/` CSS Grid `<select>` 横溢れ防止と COI リロード競合解消のマルチビューポート（320/375/412/768px）自動検証 — 状態: **未着手**
##### T3156.1.2 [高][UI] `#chat` ウィンドウイング時のスクロール保持・DOM ID 整合・音声/添付/分岐バー共存の E2E 保護 — 状態: **未着手**

#### T3156.2 [中][UX] アクセシビリティ・テーマ・日英 i18n・オフライン PWA 整備 — 状態: **未着手**
##### T3156.2.1 [中][UX] 全ページのキーボード操作・ARIA・ライト/ダーク/高コントラスト視認性・日英表記（2,121 モデル名/ライセンス/サイズ）同期監査 — 状態: **未着手**
##### T3156.2.2 [中][PWA] オフライン PWA 遷移・Service Worker 更新・回線断リカバリの通し検証 — 状態: **未着手**

### T3157 [中][台帳][文書] タスク台帳運用・全 73 ドキュメント同期・マイルストーン総合認定 — 状態: **未着手**
- 概要: 全 73 非タスク文書と実装の同期・台帳保守性向上および `T3148`〜`T3157` 全体の総合統合認定を行う。

#### T3157.1 [中][台帳] `tests/ledger.py`・`task-ledger-check.ts` 保守性と全 73 非タスク文書同期 — 状態: **未着手**
##### T3157.1.1 [中][文書] `docs/` 全 73 文書（`adding/`・`learned/`・各種ガイド）と現行実装・`support_report` の乖離ゼロ監査 — 状態: **未着手**
##### T3157.1.2 [中][台帳] `tests/ledger.py`・`task-ledger-check.ts` の構造検証強化と `CHANGELOG.md` 同期ルール定着 — 状態: **未着手**

#### T3157.2 [終盤][マイルストーン] `T3148`〜`T3157` 総合統合検証・全 CI 通過・認定レポート作成 — 状態: **未着手**
##### T3157.2.1 [終盤][検証] 全契約・単体・スモーク・フル CI・クロスプラットフォーム結果の統合監査 — 状態: **未着手**
##### T3157.2.2 [終盤][記録] 認定レポートを `docs/notes/milestones/t3157-final-certification.md` へ記録し `CHANGELOG.md` を同期 — 状態: **未着手**
