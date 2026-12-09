# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T907 [高][実機][ベンチマーク] iPhone Safari 実機保護（`maxBufferSize` / Jetsam OOM ガード）と 2026-12-10 実測記録アーカイブ — 未着手
  - [ ] T907.1 [高][ベンチマーク] `gpuPlan`・`src/benchmark/gpu.ts` への `maxBufferSize`・モバイルメモリ上限ガード追加 — 未着手
    - [ ] T907.1.1 [高][ベンチマーク] `gpuPlan()` で `adapter.maxBufferSize` と `deviceMemory` 不明（Safari）時に `Llama 3.2 1B` フル確保ステップを自動除外・スキップ理由記録 — 未着手
    - [ ] T907.1.2 [中][UI] `benchmark/index.html` の `GPU: full breakdown` 周辺にモバイルメモリ警告と `Run quick` 推奨表示を追加 — 未着手
    - [ ] T907.1.3 [中][テスト] `tests/bench/gpuplan.ts` に低 `maxBufferSize`（683 MiB）条件でのステップ除外テストを追加 — 未着手
  - [ ] T907.2 [中][記録] 2026-12-10 iPhone Safari 実測レポートのアーカイブ — 未着手
    - [ ] T907.2.1 [中][記録] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` に `Run quick`（`9edd852`）全計測表と環境メタデータを保存 — 未着手
    - [ ] T907.2.2 [低][記録] `2026-12-03-iphone-safari.md` との比較差分（`matmul_t2` 修正・`Next-gen kernels` 実測値）を追記 — 未着手
    - [ ] T907.2.3 [低][記録] `T551`・`T566`・`T578`・`T579.2` の見送り確定根拠と `docs/notes/owner-devices.md` の最新化を反映 — 未着手
- [ ] T908 [高][WebGPU][性能] iPhone Safari 実測に基づく `Sparse Attention`（0.10×）・`ViT`（0.50×）の CPU/GPU 自動ルーティングとシェーダ最適化 — 未着手
  - [ ] T908.1 [高][WebGPU] 方針 9 準拠の `Sparse Attention`・`ViT` 実測ベース CPU/GPU 自動ルーティング — 未着手
    - [ ] T908.1.1 [高][WebGPU] `Sparse Attention` で小規模コンテキスト長・選択ブロック数時に CPU 経路を自動選択する閾値判定を実装 — 未着手
    - [ ] T908.1.2 [高][WebGPU] `src/runtime/worker/vision.ts` でパッチ数・実測速度に基づき `ViT` を CPU/GPU 自動振り分け — 未着手
    - [ ] T908.1.3 [中][テスト] `worker-vision-webgpu-check.ts`・`extensions-dispatch-check.ts` に閾値ルーティング検証を追加 — 未着手
  - [ ] T908.2 [中][WebGPU] `ViT`・`Sparse Attention` のマルチステップ dispatch 統合とバッファ再利用 — 未着手
    - [ ] T908.2.1 [中][WebGPU] `src/runtime/gpu/vit.ts` のパッチ埋め込み・LayerNorm・双方向 Attention の単一 submit 化とバッファ再利用 — 未着手
    - [ ] T908.2.2 [中][WebGPU] `Sparse Attention` ブロックインデクサ＋選択 Flash Attention の 1 エンコーダ統合を実装 — 未着手
    - [ ] T908.2.3 [中][ベンチマーク] `benchmark/nextgen.ts` で統合前後の速度比を再計測し改善を確認 — 未着手
- [ ] T909 [高][メモリ][推論] KV キャッシュ Q8_0 量子化による長文メモリ半減（iPhone Safari・低 RAM 端末向け） — 未着手
  - [ ] T909.1 [高][Python] Python 正本での Q8_0 KV キャッシュ設計と品質検証 — 未着手
    - [ ] T909.1.1 [高][Python] `src/python/engine/` にブロックサイズ 32 の Q8_0 KV 量子化・逆量子化リファレンス関数を実装 — 未着手
    - [ ] T909.1.2 [高][テスト] 合成ランダム KV・長文コンテキスト（4,096 tok）での量子化誤差とメモリ半減を `pytest` で検証 — 未着手
    - [ ] T909.1.3 [高][評価] 主要モデル（Llama 3.2・Qwen3・Gemma 3）で FP16 KV 対 Q8_0 KV の perplexity 差分とメモリ削減量を実測 — 未着手
  - [ ] T909.2 [中][カーネル][WebGPU] WASM SIMD・WebGPU Attention の Q8_0 KV 対応と自動切替 — 未着手
    - [ ] T909.2.1 [中][CPU] `kernels/` の `flash_attn` へ Q8_0 KV 読み書き経路を実装 — 未着手
    - [ ] T909.2.2 [中][テスト] `pytest`・カーネル試験で CPU Q8_0 KV の FP16 対比数値一致を検証 — 未着手
    - [ ] T909.2.3 [中][WebGPU] WebGPU Attention シェーダの Q8_0 KV 対応と低メモリ端末／長文コンテキストでの自動有効化 — 未着手
- [ ] T910 [高][性能][Python] マルチターン Prefix KV キャッシュ再利用とシステムプロンプト KV の OPFS 永続化 — 未着手
  - [ ] T910.1 [高][Python] 共通プレフィックス一致判定と KV 位置巻き戻し再利用 — 未着手
    - [ ] T910.1.1 [高][Python] `src/python/engine/model.py`・`generation.py` に前回トークン列との最長共通プレフィックス検出を実装 — 未着手
    - [ ] T910.1.2 [高][Python] KV 位置巻き戻しと非巻き戻し層（Stateful / Delta Rule / Sliding Window）の安全フォールバック判定を実装 — 未着手
    - [ ] T910.1.3 [高][テスト] マルチターン会話・編集再送信時の出力一致（フル prefill 対 Prefix 再利用）と TTFT 短縮を `pytest` で検証 — 未着手
  - [ ] T910.2 [中][OPFS] 固定システムプロンプト／翻訳テンプレート KV の OPFS 保存・復元 — 未着手
    - [ ] T910.2.1 [中][Python] KV スナップショットのシリアライズ形式（モデル版・トークナイザハッシュ・プレフィックスハッシュ付き）を Python で定義 — 未着手
    - [ ] T910.2.2 [中][Worker] OPFS への KV スナップショット保存・読み込み・モデル更新時自動無効化を実装 — 未着手
    - [ ] T910.2.3 [中][テスト] OPFS KV スナップショットの保存→復元→生成一致およびモデル更新時の失効を E2E で検証 — 未着手
- [ ] T911 [中][WebGPU][推論] WebGPU 全位置ロジット一括出力（`forward_many_logits`）の実装と Speculative Decoding（`T880`）再評価基盤 — 未着手
  - [ ] T911.1 [中][WebGPU] `gpu/block.ts`・`forward.ts` への `forward_many_logits` 実装と Dawn CI 検証 — 未着手
    - [ ] T911.1.1 [中][WebGPU] `src/runtime/gpu/block.ts` で全位置 hidden state に対する一括 classifier 投影・ロジット読み戻し経路を実装 — 未着手
    - [ ] T911.1.2 [中][ランタイム] `src/runtime/forward.ts` へ `forwardManyLogits()` API を実装 — 未着手
    - [ ] T911.1.3 [中][テスト] WebGPU 一括ロジット出力と CPU フォールバックの全位置数値一致テストを追加 — 未着手
    - [ ] T911.1.4 [中][CI] `gpu-prompt.yml`（Dawn）へ `forward_many_logits` 数値一致検証を編入 — 未着手
  - [ ] T911.2 [低][推論] `forward_many_logits` 上での Speculative Decoding（`k=4` 一括検証）実測評価 — 未着手
    - [ ] T911.2.1 [低][推論] `engine/speculative.py` を `forwardManyLogits()` へ接続する `k=4` ドラフト一括検証プロトタイプを実装 — 未着手
    - [ ] T911.2.2 [低][ベンチマーク] 受理率 α 別（0.5 / 0.7 / 0.85）およびドラフト／ターゲット組別の実効 tok/s とメモリ増分を実測 — 未着手
    - [ ] T911.2.3 [低][運用] 実測結果に基づき `T880` のブラウザ統合採否を再判定し台帳・`docs/tasks/wont-do.md` へ反映 — 未着手
- [ ] T912 [中][UI][性能] 初期バンドル軽量化（`gpu.js` 392 kB・`wake.js` 345 kB・`shaders.js` 279 kB・`katex.js` 259 kB の遅延分割） — 未着手
  - [ ] T912.1 [中][UI] `katex`・`wake.js` のオンデマンド動的インポート化 — 未着手
    - [ ] T912.1.1 [中][UI] 数式デリミタ（`$...$` / `$$...$$`）検出時のみ `katex`（259 kB＋フォント群）を動的読み込みするよう Markdown 描画を改修 — 未着手
    - [ ] T912.1.2 [中][分析] `wake.js`（345 kB）のモジュール依存グラフとサイズ内訳を可視化し分離対象を特定 — 未着手
    - [ ] T912.1.3 [中][UI] `wake.js` の初期表示不要モジュールを動的インポートへ分離 — 未着手
  - [ ] T912.2 [中][Worker] `gpu.js`・`shaders.js` の標準量子化チャンクと新世代拡張チャンクの動的分割 — 未着手
    - [ ] T912.2.1 [中][Worker] `shaders.js`（279 kB）から MXFP4・ViT・MoE・3 値専用シェーダをモデル別動的チャンクへ分離 — 未着手
    - [ ] T912.2.2 [中][Worker] `gpu.js`（392 kB）の拡張カーネル群（Vision・MoE・MXFP4・Sparse）をモデル特性に応じた遅延ロードへ変更 — 未着手
    - [ ] T912.2.3 [中][Worker] 動的チャンク取得失敗時の安全エラー表示・CPU フォールバック動作を確認 — 未着手
  - [ ] T912.3 [中][テスト] バンドルサイズ予算・`dist-check.ts` ルール 12・初回起動回帰検証 — 未着手
    - [ ] T912.3.1 [中][テスト] `dist-check.ts` ルール 12 の通過と分割前後（`gpu.js`・`wake.js`・`shaders.js`・`katex.js`）のサイズ削減量を計測 — 未着手
    - [ ] T912.3.2 [中][テスト] 動的チャンク読込（数式表示・拡張モデル切替）の Playwright E2E を追加 — 未着手
    - [ ] T912.3.3 [中][ベンチマーク] モバイル模擬回線（Slow 4G）での初回描画・対話可能時間（TTI）短縮を計測 — 未着手
- [ ] T913 [中][CI][WGSL] `naga-cli` の `enable subgroups;` 対応追従と `validate_wgsl.ts` スキップ分岐の撤廃 — 未着手
  - [ ] T913.1 [中][CI] 上流 `wgpu` / `naga-cli` の `subgroups` 対応版更新 — 未着手
    - [ ] T913.1.1 [中][調査] 上流 `wgpu` / `naga-cli` の `enable subgroups;` 安定対応版とビルド要件を確認 — 未着手
    - [ ] T913.1.2 [中][CI] `.github/workflows/tests.yml` とローカル開発ガイドの `naga-cli` バージョンを更新 — 未着手
    - [ ] T913.1.3 [中][テスト] `naga-cli` 単体で `enable subgroups;` を含む全生成シェーダの構文・型検証通過を確認 — 未着手
  - [ ] T913.2 [中][WGSL] `validate_wgsl` スキップ分岐撤廃と全シェーダ検証化 — 未着手
    - [ ] T913.2.1 [中][WGSL] `validate_wgsl` から `subgroups` スキップ分岐を撤去し全 351 生成シェーダ＋18 `.wgsl` を検証対象化 — 未着手
    - [ ] T913.2.2 [中][テスト] 意図的な不正 `subgroups` 構文が `validate_wgsl` で確実に失敗する負例テストを追加 — 未着手
    - [ ] T913.2.3 [中][CI] CI（`tests.yml`）で全 WGSL 検証エラー 0 件の通過を確認 — 未着手
- [ ] T914 [中][UX][オフライン] 完全オフライン動作（PWA・Service Worker アプリシェル／Pyodide ランタイムキャッシュ） — 未着手
  - [ ] T914.1 [中][オフライン] Web App Manifest と `public/coi.js` によるアプリシェル・WASM・Pyodide キャッシュ — 未着手
    - [ ] T914.1.1 [中][オフライン] `manifest.webmanifest`（アイコン・テーマ色・スタンドアロン設定）を追加し `index.html` から参照 — 未着手
    - [ ] T914.1.2 [中][オフライン] `public/coi.js` にアプリシェル（HTML・JS・CSS・WASM）事前キャッシュと COI ヘッダ両立ロジックを実装 — 未着手
    - [ ] T914.1.3 [中][オフライン] Pyodide ランタイム（WASM・stdlib・wheel）の Cache API 永続キャッシュと新デプロイ時の旧キャッシュ自動パージを実装 — 未着手
    - [ ] T914.1.4 [中][テスト] `tests/contracts/coi-js-check.ts` へオフラインキャッシュ・更新パージ契約テストを追加 — 未着手
  - [ ] T914.2 [低][UX] オフライン状態検知とキャッシュ済みモデル自動フィルタ — 未着手
    - [ ] T914.2.1 [低][UX] `navigator.onLine` 変化検知バナーとオフライン起動ガイドを UI へ実装 — 未着手
    - [ ] T914.2.2 [低][UX] オフライン時に OPFS 保存済みモデルのみ自動絞り込み表示するフィルタ連動を実装 — 未着手
    - [ ] T914.2.3 [低][テスト] Playwright `context.setOffline(true)` でのキャッシュ済みモデル起動・推論 E2E を追加 — 未着手
- [ ] T915 [中][UX][永続化] 会話履歴のローカル永続化（リロード復元・マルチスレッド）と Python シリアライズ書き出し — 未着手
  - [ ] T915.1 [中][UX] ローカル会話履歴の永続化とスレッド切替 — 未着手
    - [ ] T915.1.1 [中][UX] IndexedDB / OPFS による会話スレッド永続化スキーマと自動保存ロジックを実装 — 未着手
    - [ ] T915.1.2 [中][UX] ページリロード時のアクティブスレッド自動復元と新規作成・タイトル変更・削除操作を実装 — 未着手
    - [ ] T915.1.3 [低][UI] サイドバー／モバイルドロワーによるスレッド一覧切替と検索を実装 — 未着手
  - [ ] T915.2 [低][Python] 会話履歴の Markdown / JSON エクスポート・インポート — 未着手
    - [ ] T915.2.1 [低][Python] Python 側での会話履歴 Markdown / JSON シリアライズ・デシリアライズ（版管理付き）を実装 — 未着手
    - [ ] T915.2.2 [低][UI] チャット画面へ JSON/Markdown エクスポート・インポートボタンを追加 — 未着手
    - [ ] T915.2.3 [低][テスト] 永続化・書き出し・読み込みラウンドトリップと破損ファイル拒否の `pytest`・E2E を追加 — 未着手
- [ ] T916 [中][推論][Python] JSON Schema / 文法制約付きサンプリングの Python 正本実装と `/decide/` 強化 — 未着手
  - [ ] T916.1 [中][Python] Python 文法ベースロジットマスク（`src/python/engine/grammar.py`）の実装 — 未着手
    - [ ] T916.1.1 [中][Python] 軽量 JSON / JSON Schema 状態機械と許可トークンマスク生成を `src/python/engine/grammar.py` に実装 — 未着手
    - [ ] T916.1.2 [中][Python] `src/python/engine/sampler.py` へロジットマスクフックを結線 — 未着手
    - [ ] T916.1.3 [中][ベンチマーク] 1 トークンあたりのマスク生成オーバーヘッド（ms/tok）を計測・検証 — 未着手
  - [ ] T916.2 [中][UI] `/decide/` への構造化出力強制モード統合と検証 — 未着手
    - [ ] T916.2.1 [中][Python] `src/python/engine/decide.py` へ JSON Schema 制約付きサンプリングモードを結線 — 未着手
    - [ ] T916.2.2 [中][UI] `/decide/` ページへスキーマ強制トグルと制約違反ゼロ表示を追加 — 未着手
    - [ ] T916.2.3 [中][テスト] `pytest` でネスト・配列・enum を含む複雑 JSON Schema の 100% パース成功を自動検証 — 未着手
- [ ] T917 [中][Python][エコシステム] `pyodide-llm` Python パッケージ公開 API（Pure Python Wheel・JupyterLite / Pyodide 3 行利用） — 未着手
  - [ ] T917.1 [中][Python] 公開 Python API ファサードと `pyproject.toml` パッケージ化 — 未着手
    - [ ] T917.1.1 [中][Python] `pyodide_llm` 公開 API のコア操作（`load()`・`generate()`・ストリーミングイテレータ）を実装 — 未着手
    - [ ] T917.1.2 [中][Python] 翻訳・判定 API（`translate()`・`decide()`）と型スタブ（`py.typed`）を整備 — 未着手
    - [ ] T917.1.3 [中][ビルド] `pyproject.toml` で Pure Python Wheel（`.whl`）をビルド可能にし、メタデータ・収録ファイル・依存関係を検証 — 未着手
  - [ ] T917.2 [低][ドキュメント] JupyterLite / 汎用 Pyodide からの利用検証と導入ガイド — 未着手
    - [ ] T917.2.1 [低][テスト] 独立した Pyodide 環境で `micropip` / `.whl` 読み込み→モデル推論の最小 E2E 動作を確認 — 未着手
    - [ ] T917.2.2 [低][テスト] ローカル CPython 環境での `.whl` インストール→推論・翻訳 `pytest` 検証を追加 — 未着手
    - [ ] T917.2.3 [低][ドキュメント] `README.md`・`docs/` に Python API リファレンスと JupyterLite 3 行クイックスタートを追記 — 未着手
- [ ] T918 [中][CI][運用] 14 GitHub Actions ワークフローの実行時間・キャッシュ最適化とパイプライン簡素化 — 未着手
  - [ ] T918.1 [中][CI] ビルド・`naga`・WASM・Pyodide キャッシュ効率化とパスフィルタ最適化 — 未着手
    - [ ] T918.1.1 [中][CI] `deploy.yml`・`tests.yml`・`browsers.yml` の工程別所要時間を計測しボトルネック一覧を作成 — 未着手
    - [ ] T918.1.2 [中][CI] `naga-cli`・WASM カーネル・npm・pip キャッシュ鍵と並列ジョブ分割を最適化 — 未着手
    - [ ] T918.1.3 [中][CI] ドキュメント／台帳のみ変更時の不要ビルド・不要テストを安全にスキップするパスフィルタを整備 — 未着手
  - [ ] T918.2 [低][CI] `T967`〜`T971` 進行に連動した重複 TS 契約ジョブの `pytest` 集約 — 未着手
    - [ ] T918.2.1 [低][CI] Python へ移行完了した静的検査を `pytest` 単一ジョブへ統合し Node 起動コストを削減 — 未着手
    - [ ] T918.2.2 [低][CI] 全ワークフローのジョブ実行時間を `GITHUB_STEP_SUMMARY` へ統一出力 — 未着手
    - [ ] T918.2.3 [低][テスト] 最適化前後でテスト網羅の欠落がないことを `workflows-check` で検証 — 未着手
- [ ] T919 [低][型安全][整理] TypeScript 非 null アサーション（`!` 141→80 以下）と型キャスト（118→60 以下）の第 3 段階削減 — 未着手
  - [ ] T919.1 [低][型安全] `src/benchmark/`・`src/page/` の非 null アサーションとキャスト削減 — 未着手
    - [ ] T919.1.1 [低][型安全] `src/benchmark/` の DOM 要素取得・テーブル整形の `!` と `as` を型ガードへ置換 — 未着手
    - [ ] T919.1.2 [低][型安全] `src/page/` のコンポーネント・イベント処理の `!` と `as` を型ガードへ置換 — 未着手
    - [ ] T919.1.3 [低][テスト] `src/benchmark/`・`src/page/` 削減後の `npm run types`・UI 契約テスト通過を確認 — 未着手
  - [ ] T919.2 [低][型安全] `src/runtime/` の削減と `tests/types.ts` 上限引き下げ — 未着手
    - [ ] T919.2.1 [低][型安全] `src/runtime/gpu/`・`src/runtime/forward/` 境界の残存 `!` と `as` を整理 — 未着手
    - [ ] T919.2.2 [低][型安全] `src/runtime/worker/`・`src/runtime/kept/` の残存 `!` と `as` を整理 — 未着手
    - [ ] T919.2.3 [低][CI] `tests/types.ts` の `SURE_MOST`（≤80）・`CAST_MOST`（≤60）を引き下げ `npm run types` 通過を確認 — 未着手
- [ ] T920 [低][カタログ][UX] 大型・3 値モデルのメモリ警告閾値統一（`T691` 残課題）と `maxBufferSize` 連動互換ガイド — 未着手
  - [ ] T920.1 [低][カタログ] 4 GB / 8 GB / 16 GB 警告閾値と文面の統一（`T691` 残課題解消） — 未着手
    - [ ] T920.1.1 [低][設計] Ternary Bonsai 4B（4 GB 端末）・Saluki 27B（8 GB 端末）・約 8,000 MB 対 16 GB 表記の統一閾値仕様を確定 — 未着手
    - [ ] T920.1.2 [低][カタログ] `src/models/memory.ts` と `catalog/models.json` のメモリ警告文面を新閾値へ反映 — 未着手
    - [ ] T920.1.3 [低][テスト] `tests/contracts/models-check.ts` を新閾値に合わせて更新し全 237 モデルの整合を検証 — 未着手
  - [ ] T920.2 [低][UI] WebGPU `maxBufferSize`・モバイル上限に連動した `ModelPicker` 互換バッジ表示 — 未着手
    - [ ] T920.2.1 [低][UI] 端末メモリおよび `adapter.limits.maxBufferSize` とモデル要件を照合する適合判定ロジックを実装 — 未着手
    - [ ] T920.2.2 [低][UI] `ModelPicker.tsx` に超過モデルの事前注意バッジと軽量代替モデル案内リンクを表示 — 未着手
    - [ ] T920.2.3 [低][テスト] `tests/contracts/picker-ui-check.ts` へ低 `maxBufferSize`（683 MiB）時のバッジ表示契約テストを追加 — 未着手
- [ ] T921 [低][CI][ベンチマーク] `Run quick`（`?run=quick`・`T900`）の `bench-check.ts` ブラウザ E2E 編入 — 未着手
  - [ ] T921.1 [低][テスト] `tests/bench/bench-check.ts` への `?run=quick` 実行検証追加 — 未着手
    - [ ] T921.1.1 [低][テスト] `tests/bench/bench-check.ts` に `?run=quick` 実行フラグと 4 セクション（`device`・`cpu`・`gpu`・`nextgen`）完走アサーションを追加 — 未着手
    - [ ] T921.1.2 [低][テスト] 5 段階 GPU 計画（`quick` モード）および重い 19 段階ステップ除外の検証を追加 — 未着手
    - [ ] T921.1.3 [低][テスト] `?run=quick` 終了後の Markdown・JSON エクスポート構造と必須キー整合を検証 — 未着手
  - [ ] T921.2 [低][CI] CI ワークフロー編入とモバイル軽量モード回帰監視 — 未着手
    - [ ] T921.2.1 [低][CI] `.github/workflows/bench.yml` へ `?run=quick` E2E 検証ジョブを編入 — 未着手
    - [ ] T921.2.2 [低][CI] `?run=quick` 完走時間・メモリ上限の閾値アラートを CI へ追加 — 未着手
    - [ ] T921.2.3 [低][ドキュメント] `docs/notes/dev-setup.md`・`docs/agents/verification.md` に `?run=quick` 検証手順を追記 — 未着手
- [ ] T922 [低][マルチモーダル][UX] マルチモーダル添付 UX 拡充（貼付・複数画像・パッチ予算表示・モバイル軽量リサイズ） — 未着手
  - [ ] T922.1 [低][UI] 画像添付導線とパッチトークン予算表示の強化 — 未着手
    - [ ] T922.1.1 [低][UI] `src/page/image.ts` へクリップボード貼付（Ctrl+V）とドラッグ＆ドロップ取込を実装 — 未着手
    - [ ] T922.1.2 [低][UI] 複数画像のサムネイル一覧・個別削除・並び替えプレビュー UI を実装 — 未着手
    - [ ] T922.1.3 [低][Python] Python 側 `mmproj.py` のパッチ計算と連動した想定消費トークン数・メモリ目安表示を実装 — 未着手
  - [ ] T922.2 [低][実機] モバイル高解像度画像の自動軽量リサイズと E2E 検証 — 未着手
    - [ ] T922.2.1 [低][実機] iPhone 写真ライブラリ由来の高解像度画像（EXIF 回転補正含む）をモデル上限解像度へ事前縮小 — 未着手
    - [ ] T922.2.2 [低][実機] 非対応ファイル形式・サイズ超過時の安全エラーメッセージと添付クリアを実装 — 未着手
    - [ ] T922.2.3 [低][テスト] `tests/browser/` に複数画像貼付・自動リサイズ・キャンセルの E2E テストを追加 — 未着手
- [ ] T923 [低][品質][評価] Python 正本による量子化フォーマット横断の自動品質回帰ベンチ（Q8_0 / Q4_K / MXFP4 / 3 値 / 1-bit） — 未着手
  - [ ] T923.1 [低][Python] 多言語・タスク横断ミニ評価セットと Perplexity / 出力一致ランナー — 未着手
    - [ ] T923.1.1 [低][Python] `tests/eval/` に日本語・英語・コード・翻訳の固定ミニ評価データセットを整備 — 未着手
    - [ ] T923.1.2 [低][Python] 量子化形式横断で Perplexity・厳密一致率・BLEU/chrF を算出する Python 評価ランナーを実装 — 未着手
    - [ ] T923.1.3 [低][評価] Q8_0・Q4_K・MXFP4・3 値・1-bit 各形式のベースライン値を計測し JSON 記録 — 未着手
  - [ ] T923.2 [低][CI] 品質劣化閾値チェックと回帰レポート自動生成 — 未着手
    - [ ] T923.2.1 [低][Python] ベースライン比の Perplexity 悪化閾値判定ロジックを実装 — 未着手
    - [ ] T923.2.2 [低][Python] フォーマット横断の Markdown 比較表自動生成を実装 — 未着手
    - [ ] T923.2.3 [低][CI] 量子化・カーネル変更 PR および手動起動ワークフローで回帰レポートを出力 — 未着手
- [ ] T924 [中][セキュリティ][Python] 外部モデル入力（`?hf=`・GGUF・safetensors・Jinja テンプレート・Markdown 出力）の防御強化と Python 境界ファズテスト — 未着手
  - [ ] T924.1 [中][Python] 外部チェックポイント／テンプレートパーサの上限ガードと `pytest` ファズテスト — 未着手
    - [ ] T924.1.1 [中][Python] `gguf.py`・`readers.py` に異常ヘッダ長・巨大テンソル次元・負オフセットの境界ガードを追加 — 未着手
    - [ ] T924.1.2 [中][Python] `template.py`・`tokenizer.py` に過深ネスト・ループステップ上限・破損 UTF-8・語彙上限ガードを追加 — 未着手
    - [ ] T924.1.3 [中][テスト] `tests/unit/` に破損 GGUF・悪意あるメタデータ・異常 Jinja テンプレートの境界ファズ `pytest` を追加 — 未着手
  - [ ] T924.2 [中][UI][セキュリティ] CSP 厳格化と生成 Markdown 出力サニタイズ検証 — 未着手
    - [ ] T924.2.1 [中][UI] `index.html`・`benchmark/index.html`・`decide/index.html` の CSP を整理し不要な権限・インラインスクリプトを排除 — 未着手
    - [ ] T924.2.2 [中][UI] `?hf=` リポジトリ名・ブランチ名の厳格バリデーション（パストラバーサル・プロトコル混入拒否）を強化 — 未着手
    - [ ] T924.2.3 [中][テスト] `tests/contracts/markdown-check.ts` に SVG・数式・コードブロック・リンク経由の XSS 回帰テストを拡充 — 未着手
- [ ] T925 [低][開発者体験][Python] モデル診断・トークン確率（Top-k / Logprobs）＆レイヤー検査ビューアの Python 実装 — 未着手
  - [ ] T925.1 [低][Python] Python 側 Top-k 確率・エントロピー・層別診断トレース API — 未着手
    - [ ] T925.1.1 [低][Python] `generation.py`・`sampler.py` に任意有効化できる Top-k 候補確率・Logprobs・エントロピー出力フックを実装 — 未着手
    - [ ] T925.1.2 [低][Python] 層別活性値レンジ（min/max/norm）と NaN/Inf 発生層を要約する診断ダンプ機能を実装 — 未着手
    - [ ] T925.1.3 [低][テスト] `pytest` で Top-k 確率合計・エントロピー計算・NaN 検知精度を検証 — 未着手
  - [ ] T925.2 [低][UI] トークン確率インスペクタと診断レポートコピー UI — 未着手
    - [ ] T925.2.1 [低][UI] 回答トークンのホバー／タップで Top-5 候補・確率・生成 ms を表示するインスペクタ UI を実装 — 未着手
    - [ ] T925.2.2 [低][UI] 層別診断サマリの表示パネルと JSON/Markdown コピーボタンを追加 — 未着手
    - [ ] T925.2.3 [低][テスト] 診断モードオフ時のゼロオーバーヘッドとオン時の出力一致を検証 — 未着手
- [ ] T926 [低][実機][Python] マルチ端末ベンチマーク JSON 集約（Python）と `docs/performance.md` 実測比較表の自動生成 — 未着手
  - [ ] T926.1 [低][Python] `/benchmark/` JSON 集約・比較表生成スクリプトの実装 — 未着手
    - [ ] T926.1.1 [低][Python] `docs/notes/benchmarks/*.json` の共通スキーマ検証と正規化ローダを実装 — 未着手
    - [ ] T926.1.2 [低][Python] `scripts/summarize_benchmarks.py` で端末横断 Markdown 比較表・`--check` 差分検知を実装 — 未着手
    - [ ] T926.1.3 [低][テスト] `pytest` で複数端末 JSON（`Run quick`・`Run all` 混在）の集計・欠損ハンドリングを検証 — 未着手
  - [ ] T926.2 [低][ドキュメント] 実測アーカイブ拡充と `docs/performance.md` 同期 — 未着手
    - [ ] T926.2.1 [低][記録] iPhone Safari（2026-12-10）をはじめ手元実機の JSON アーカイブを `docs/notes/benchmarks/` へ統一形式で保存 — 未着手
    - [ ] T926.2.2 [低][ドキュメント] `docs/performance.md` の実測比較表を自動生成マーカー区間へ同期 — 未着手
    - [ ] T926.2.3 [低][CI] `summarize_benchmarks.py --check` で `docs/performance.md` の手編集ドリフトを自動検知 — 未着手
- [ ] T927 [低][UI][i18n] 3 ページ（チャット・`/benchmark/`・`/decide/`）の日英自動切替（i18n）とキーボード操作・a11y 完全対応 — 未着手
  - [ ] T927.1 [低][UI] 日英メッセージカタログ整備と自動・手動言語切替 — 未着手
    - [ ] T927.1.1 [低][UI] チャット・`/benchmark/`・`/decide/` の全固定文言を抽出し日英メッセージ辞書（`ja`/`en`）を整備 — 未着手
    - [ ] T927.1.2 [低][UI] `navigator.language` 初期判定・手動言語切替トグル・設定永続化を 3 ページへ実装 — 未着手
    - [ ] T927.1.3 [低][テスト] 日英キー欠落・プレースホルダ不一致を検出する静的テストを追加 — 未着手
  - [ ] T927.2 [低][UI] キーボードショートカットと a11y 検証拡充 — 未着手
    - [ ] T927.2.1 [低][UI] 送信・生成停止（Esc）・モデル検索（`/`）・新規会話のキーボードショートカットとヘルプ一覧を実装 — 未着手
    - [ ] T927.2.2 [低][UI] 3 ページの ARIA 属性・フォーカスリング・モーダルフォーカストラップを補完 — 未着手
    - [ ] T927.2.3 [低][テスト] `tests/contracts/ui-a11y-check.ts` を `/benchmark/`・`/decide/` を含む 3 ページ全体へ拡張 — 未着手
- [ ] T928 [中][Python][機能] ブラウザ内ローカル Embeddings 抽出と Python（NumPy）軽量文書 RAG — 未着手
  - [ ] T928.1 [中][Python] Python 正本での Embeddings 抽出・チャンク分割・コサイン類似度検索 — 未着手
    - [ ] T928.1.1 [中][Python] `src/python/engine/embeddings.py` で hidden state の mean pooling・L2 正規化による埋め込み抽出を実装 — 未着手
    - [ ] T928.1.2 [中][Python] `src/python/engine/rag.py` にオーバーラップ付き文書チャンク分割と NumPy ベクトル索引構築を実装 — 未着手
    - [ ] T928.1.3 [中][Python] コサイン類似度 top-k 検索とコンテキスト長予算内に収める引用プロンプト組立を実装 — 未着手
  - [ ] T928.2 [低][UI] ローカル文書ドロップ・検索ヒット表示 UI と検証 — 未着手
    - [ ] T928.2.1 [低][UI] チャット画面への `.md` / `.txt` / コードファイル添付とインデックス進捗表示を実装 — 未着手
    - [ ] T928.2.2 [低][UI] 回答下部への引用チャンク・類似度スコア折りたたみ表示を追加 — 未着手
    - [ ] T928.2.3 [低][テスト] `pytest` でチャンク分割・検索再現率・プロンプト長上限遵守を検証 — 未着手
- [ ] T929 [中][Python][エージェント] 既存 Pyodide サンドボックスを活用したローカル Code Interpreter（Python ツール呼び出し） — 未着手
  - [ ] T929.1 [中][Python] Python ツール呼び出しプロトコルと安全実行ラッパ — 未着手
    - [ ] T929.1.1 [中][Python] `src/python/engine/tools.py` で Python コード実行要求の抽出・結果再注入ループを実装 — 未着手
    - [ ] T929.1.2 [中][Python] 許可モジュール制限（`math`・`numpy`・`json` 等）と AST 危険構文拒否ガードを実装 — 未着手
    - [ ] T929.1.3 [中][Python] 実行時間上限・標準出力バイト上限・例外整形を備えたサンドボックス実行ラッパを実装 — 未着手
  - [ ] T929.2 [低][UI] ツール実行承認トグル・結果表示 UI と検証 — 未着手
    - [ ] T929.2.1 [低][UI] チャット画面に Python 実行オン／オフ（既定オフ）と実行前手動承認ダイアログを追加 — 未着手
    - [ ] T929.2.2 [低][UI] 実行コード・標準出力・エラーの折りたたみ結果カード表示を実装 — 未着手
    - [ ] T929.2.3 [低][テスト] `pytest` で算術・集計ツール呼び出しラウンドトリップとタイムアウト／危険構文遮断を検証 — 未着手
- [ ] T930 [低][API][エコシステム] OpenAI 互換ストリーミング API ファサード（`chat.completions` 互換 JS/Python クライアント） — 未着手
  - [ ] T930.1 [低][Python] Python 側 OpenAI 互換リクエスト／チャンク整形 — 未着手
    - [ ] T930.1.1 [低][Python] `src/python/engine/openai_compat.py` で `chat.completions` 互換リクエスト正規化と `usage` 集計を実装 — 未着手
    - [ ] T930.1.2 [低][Python] `stream: true` 用の `chat.completion.chunk` デルタ生成と `finish_reason` 付与を実装 — 未着手
    - [ ] T930.1.3 [低][テスト] `pytest` で非ストリーミング／ストリーミング双方の OpenAI スキーマ互換を検証 — 未着手
  - [ ] T930.2 [低][API] 薄いブラウザクライアントラッパと利用例 — 未着手
    - [ ] T930.2.1 [低][API] Worker を包む薄い `createLocalClient()`（`chat.completions.create()`・`AbortSignal` 対応）を公開 — 未着手
    - [ ] T930.2.2 [低][テスト] ブラウザクライアントのストリーミング・中断・エラー契約テストを追加 — 未着手
    - [ ] T930.2.3 [低][ドキュメント] 外部アプリからの差し替え利用サンプルと API リファレンスを整備 — 未着手
- [ ] T931 [中][信頼性][実機] OPFS 途中中断キャッシュの自動修復・GC とモバイルサーマルスロットル適応制御 — 未着手
  - [ ] T931.1 [中][OPFS] 不完全・孤立 OPFS キャッシュの自動検知とガベージコレクション — 未着手
    - [ ] T931.1.1 [中][Python] チェックポイントマニフェスト（チャンク数・合計バイト・版）の整合検証ロジックを Python で実装 — 未着手
    - [ ] T931.1.2 [中][Worker] 起動時の孤立・途中中断 OPFS チャンク自動検出と安全ガベージコレクションを実装 — 未着手
    - [ ] T931.1.3 [中][UI] OPFS 管理 UI へ破損キャッシュ修復・ワンクリック再取得導線と契約テストを追加 — 未着手
  - [ ] T931.2 [低][実機] モバイル連続生成時のサーマルスロットル検知と適応制御 — 未着手
    - [ ] T931.2.1 [低][Python] 生成中の直近 tok/s 移動平均から熱垂れ低下を検知するロジックを Python 側へ実装 — 未着手
    - [ ] T931.2.2 [低][実機] 熱垂れ検知時のスレッド数／バッチ負荷緩和と控えめな状態表示を実装 — 未着手
    - [ ] T931.2.3 [低][テスト] 擬似遅延データによる検知・緩和・回復判定の `pytest` 単体テストを追加 — 未着手
- [ ] T932 [低][OPFS][UX] 変換済み OPFS モデルのファイル書き出し／再取り込みとカスタム設定プリセット共有 — 未着手
  - [ ] T932.1 [低][OPFS] 変換済みチェックポイントの書き出し・再取り込み — 未着手
    - [ ] T932.1.1 [低][OPFS] OPFS 保存済みチェックポイント＋マニフェストのストリーミングファイル書き出しを実装 — 未着手
    - [ ] T932.1.2 [低][OPFS] 書き出しファイルのハッシュ・版整合検証付き OPFS 再取り込みを実装 — 未着手
    - [ ] T932.1.3 [低][テスト] 書き出し→削除→再取り込み→推論一致の E2E 検証を追加 — 未着手
  - [ ] T932.2 [低][UX] カスタムプリセット（モデル・システムプロンプト・生成設定）の URL / JSON 共有 — 未着手
    - [ ] T932.2.1 [低][Python] プリセット定義（モデル・システムプロンプト・生成パラメータ）のシリアライズ・バリデーションを Python で実装 — 未着手
    - [ ] T932.2.2 [低][UI] プリセット保存・URL コピー・JSON 読み込み導線を UI へ追加 — 未着手
    - [ ] T932.2.3 [低][テスト] プリセット URL 復元と不正パラメータ拒否の単体・E2E テストを追加 — 未着手
- [ ] T933 [低][UI][Python] 2 モデル／量子化方式の同一プロンプト比較モード（出力・tok/s・TTFT 並列比較） — 未着手
  - [ ] T933.1 [低][Python] 比較セッション管理と差分・速度サマリ整形 — 未着手
    - [ ] T933.1.1 [低][Python] `src/python/engine/compare.py` で 2 モデル実行セッション状態とメトリクス（TTFT・tok/s・メモリ）記録を実装 — 未着手
    - [ ] T933.1.2 [低][Python] 出力差分サマリと Markdown 比較表エクスポータを実装 — 未着手
    - [ ] T933.1.3 [低][テスト] `pytest` で比較レポート生成・片側失敗／欠損ケースを検証 — 未着手
  - [ ] T933.2 [低][UI] 省メモリ逐次実行 2 ペイン比較 UI — 未着手
    - [ ] T933.2.1 [低][UI] モデル A 実行→メモリ完全解放→モデル B 実行の省メモリ逐次オーケストレーションを実装 — 未着手
    - [ ] T933.2.2 [低][UI] 2 ペイン並列出力表示・速度比較バッジ・Markdown コピーボタンを実装 — 未着手
    - [ ] T933.2.3 [低][テスト] 比較モードの基本動作・途中中断キャンセルをブラウザテストで検証 — 未着手
- [ ] T934 [低][UX][音声] ブラウザ標準 Web Speech API（音声入力・文単位ストリーミング読み上げ）によるゼロ容量ハンズフリー対話 — 未着手
  - [ ] T934.1 [低][Python] 日本語・英語の文境界ストリーミング分割（`sentence_stream.py`） — 未着手
    - [ ] T934.1.1 [低][Python] `src/python/engine/sentence_stream.py` で日英句点・改行による文境界ストリーミングバッファを実装 — 未着手
    - [ ] T934.1.2 [低][Python] コードブロック・URL・Markdown 記号の読み上げ除外フィルタを実装 — 未着手
    - [ ] T934.1.3 [低][テスト] `pytest` で日英混在・Markdown 記号・省略記号を含む文分割境界を検証 — 未着手
  - [ ] T934.2 [低][UI] マイク入力・自動読み上げトグルと非対応ブラウザ安全フォールバック — 未着手
    - [ ] T934.2.1 [低][UI] `SpeechRecognition` 音声入力ボタンと発話確定送信フローを実装 — 未着手
    - [ ] T934.2.2 [低][UI] `speechSynthesis` 文単位読み上げキュー・停止制御（既定オフ・非対応環境では自動非表示）を実装 — 未着手
    - [ ] T934.2.3 [低][テスト] モック API による音声開始・中断・非対応フォールバックの契約テストを追加 — 未着手
- [ ] T935 [中][Python][CLI] `python -m pyodide_llm` 統合 CLI（対話・一括翻訳・変換・評価）の整備 — 未着手
  - [ ] T935.1 [中][Python] サブコマンド CLI 実装とネイティブカーネル自動検出 — 未着手
    - [ ] T935.1.1 [中][Python] `python -m pyodide_llm` の引数解析基盤と `chat`・`translate` サブコマンドを実装 — 未着手
    - [ ] T935.1.2 [中][Python] `convert`・`eval` サブコマンドと共通モデル解決オプションを実装 — 未着手
    - [ ] T935.1.3 [中][Python] ローカルビルド済み `simdkernel.so` の自動検出と純 NumPy フォールバック切替を整備 — 未着手
  - [ ] T935.2 [低][テスト] パイプ入出力・JSON 出力対応と `pytest` CLI 検証 — 未着手
    - [ ] T935.2.1 [低][Python] 標準入力パイプからの一括翻訳・バッチ処理モードを実装 — 未着手
    - [ ] T935.2.2 [低][Python] `--json` 機械可読出力と適切な終了コード設計を実装 — 未着手
    - [ ] T935.2.3 [低][テスト] `tests/unit/` に全サブコマンド・パイプ・エラー終了の `pytest` 検証を追加 — 未着手
- [ ] T936 [低][推論][Python] コンテキスト長超過時の自動スライドウィンドウ／Attention Sink 圧縮の Python 実装 — 未着手
  - [ ] T936.1 [低][Python] Attention Sink（先頭保持）＋KV スライド／中間要約圧縮（`context_window.py`） — 未着手
    - [ ] T936.1.1 [低][Python] `src/python/engine/context_window.py` で Attention Sink（先頭システムトークン保持）境界計算を実装 — 未着手
    - [ ] T936.1.2 [低][Python] ローリング KV スライド・RoPE 位置再計算・中間ターン要約圧縮フォールバックを実装 — 未着手
    - [ ] T936.1.3 [低][テスト] `pytest` で `seq_len` 超過時の位置整合・RoPE 位相・システム指示維持を検証 — 未着手
  - [ ] T936.2 [低][UI] コンテキスト残量バーと自動圧縮通知表示 — 未着手
    - [ ] T936.2.1 [低][UI] チャット入力欄付近に現在トークン数／上限ゲージを表示 — 未着手
    - [ ] T936.2.2 [低][UI] 自動圧縮発生時の控えめなトースト通知と圧縮件数表示を実装 — 未着手
    - [ ] T936.2.3 [低][テスト] ゲージ更新と圧縮イベント表示の契約テストを追加 — 未着手
- [ ] T937 [低][推論][Python] ローカル LoRA アダプタ（`.safetensors`）の変換時マージ（Python 正本） — 未着手
  - [ ] T937.1 [低][Python] LoRA メタ解析と変換時マージ（`src/python/convert/lora.py`） — 未着手
    - [ ] T937.1.1 [低][Python] `src/python/convert/lora.py` で `adapter_config.json`（`r`・`lora_alpha`・`target_modules`）解析を実装 — 未着手
    - [ ] T937.1.2 [低][Python] `lora_A`/`lora_B` のスケーリング加算マージ（$W' = W + (\alpha / r) B A$）と再量子化パイプラインを実装 — 未着手
    - [ ] T937.1.3 [低][テスト] `pytest` で小規模ダミーモデルに対する LoRA マージ後の FP32 リファレンス数値一致を検証 — 未着手
  - [ ] T937.2 [低][UI] `?lora=` / ローカル LoRA ファイル指定導線 — 未着手
    - [ ] T937.2.1 [低][UI] URL パラメータ（`?lora=`）とカスタムモデル設定欄のローカル LoRA ファイル指定導線を実装 — 未着手
    - [ ] T937.2.2 [低][OPFS] ベースモデルと衝突しない LoRA ハッシュ付き OPFS キャッシュ鍵分離を実装 — 未着手
    - [ ] T937.2.3 [低][テスト] LoRA 指定時のキャッシュ鍵分離・マージ済み再起動の E2E 検証を追加 — 未着手
- [ ] T938 [低][品質][Python] Python コードベース厳格化（`pyright` strict 化・`ruff` 拡充・500 行超モジュール分割） — 未着手
  - [ ] T938.1 [低][Python] `pyright`・`ruff` ルール強化と型注釈補完 — 未着手
    - [ ] T938.1.1 [低][Python] `pyproject.toml` の `pyright` 厳格度・`ruff` ルールを段階引き上げする設定を整備 — 未着手
    - [ ] T938.1.2 [低][Python] `src/python/` の未注釈関数・暗黙 `Any`・`per-file-ignores` を順次解消 — 未着手
    - [ ] T938.1.3 [低][CI] `npm run lint`（`ruff`＋`pyright`）で Python 型・品質回帰を常時ブロック — 未着手
  - [ ] T938.2 [低][整理] 500 行超の `src/python/` 肥大モジュール分割 — 未着手
    - [ ] T938.2.1 [低][整理] `mmproj.py`（576 行）・`document.py`（560 行）を責務別サブモジュールへ分割 — 未着手
    - [ ] T938.2.2 [低][整理] `conduct.py`（524 行）・`layouts.py`（506 行）を責務別サブモジュールへ分割 — 未着手
    - [ ] T938.2.3 [低][テスト] 分割後の全 `pytest`・`scripts/python_archive.py`・ブラウザ E2E 通過を確認 — 未着手
- [ ] T939 [低][ドキュメント][運用] `CHANGELOG.md` 自動生成（Python）とコントリビュータ向けドキュメント最新化 — 未着手
  - [ ] T939.1 [低][Python] `docs/tasks/T*.md` からの `CHANGELOG.md` 自動生成 — 未着手
    - [ ] T939.1.1 [低][Python] `docs/tasks/T*.md` から日付・タグ・要約を抽出するパーサを `scripts/gen_changelog.py` に実装 — 未着手
    - [ ] T939.1.2 [低][Python] 日付・領域別の再現可能な `CHANGELOG.md` 出力と `--check` 差分検査を実装 — 未着手
    - [ ] T939.1.3 [低][テスト] `pytest` で `gen_changelog.py --check` と出力決定論性を検証 — 未着手
  - [ ] T939.2 [低][ドキュメント] `docs/notes/adding/` の Python 正本対応とリンク切れ自動検査 — 未着手
    - [ ] T939.2.1 [低][ドキュメント] `docs/notes/adding/`（モデル家族・量子化・カーネル追加ガイド）を最新構成へ更新 — 未着手
    - [ ] T939.2.2 [低][テスト] `docs/` 全体の内部相対リンク切れ・孤立ページを検出する `pytest` 検査を追加 — 未着手
    - [ ] T939.2.3 [低][CI] リンク切れ・`CHANGELOG.md` 鮮度チェックを CI へ編入 — 未着手
- [ ] T940 [低][コンテナ][Python] `Dockerfile` マルチステージ軽量化・`.dockerignore` 追加・COI 対応 Python 静的サーバ化 — 未着手
  - [ ] T940.1 [低][コンテナ] `.dockerignore` 追加と `Dockerfile` マルチステージビルド化 — 未着手
    - [ ] T940.1.1 [低][コンテナ] `.dockerignore` を追加し `.git/`・`node_modules/`・`.tmp/`・`.venv/`・ローカルチェックポイントの混入を排除 — 未着手
    - [ ] T940.1.2 [低][コンテナ] `Dockerfile` をビルド段（Node＋Python）と軽量実行段（Python slim＋`dist/` のみ）のマルチステージへ分割 — 未着手
    - [ ] T940.1.3 [低][テスト] コンテナイメージサイズ削減量と非 root ユーザ実行・起動ヘルスチェックを検証 — 未着手
  - [ ] T940.2 [低][Python] COI ヘッダ付与 Python 静的サーバ（`scripts/serve_dist.py`） — 未着手
    - [ ] T940.2.1 [低][Python] `COOP: same-origin`・`COEP: require-corp`・MIME 型（`.wasm`/`.js`/`.mjs`）を返す `scripts/serve_dist.py` を実装 — 未着手
    - [ ] T940.2.2 [低][セキュリティ] パストラバーサル拒否・ディレクトリ一覧無効化・任意ポート指定を実装 — 未着手
    - [ ] T940.2.3 [低][テスト] `pytest` で COI ヘッダ付与・404・パストラバーサル拒否を検証 — 未着手
- [ ] T941 [低][WebGPU][推論] `docs/webgpu.md` 除外条件の段階解消（Gemma 2 `SOFTCAP` Attention と Safari 小モデル GPU 配置） — 未着手
  - [ ] T941.1 [低][WebGPU] Gemma 2 `SOFTCAP` Attention の WebGPU シェーダ対応 — 未着手
    - [ ] T941.1.1 [低][WebGPU] Attention シェーダへ `tanh(score / cap) * cap` の `SOFTCAP` 経路を追加 — 未着手
    - [ ] T941.1.2 [低][WebGPU] `docs/webgpu.md` の除外条件から Gemma 2 `SOFTCAP` を解除し GPU ルーティングを有効化 — 未着手
    - [ ] T941.1.3 [低][CI] Dawn CI（`gpu-prompt.yml`）で Gemma 2 `SOFTCAP` Attention の CPU 対比数値一致を検証 — 未着手
  - [ ] T941.2 [低][WebGPU][実機] Safari（`deviceMemory` 不明）での `maxBufferSize` 基準による小モデル埋め込み／分類器 GPU 配置 — 未着手
    - [ ] T941.2.1 [低][Python] `adapter.limits.maxBufferSize` に対する安全な余裕率で小モデルの埋め込み／分類器 GPU 配置を許可する判定を実装 — 未着手
    - [ ] T941.2.2 [低][テスト] `gpufit` 単体テストで Safari 模擬条件（`deviceMemory=undefined`, `maxBufferSize=683 MiB`）の配置判定を検証 — 未着手
    - [ ] T941.2.3 [低][ドキュメント] `docs/webgpu.md` の除外条件一覧を最新挙動へ更新 — 未着手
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
- [ ] T943 [中][信頼性][マルチタブ] Web Locks API・`BroadcastChannel` によるマルチタブ排他制御と OPFS・メモリ競合防止 — 未着手
  - [ ] T943.1 [中][Python][OPFS] ロック契約の Python 正本定義と OPFS 書き込み排他（Web Locks API） — 未着手
    - [ ] T943.1.1 [中][Python] ロック種別（`opfs-write:<model_id>`・`opfs-gc`・`active-inference`）とタブ間イベント契約を Python 正本で定義 — 未着手
    - [ ] T943.1.2 [中][ランタイム] ダウンロード・変換・キャッシュ削除・GC 処理へ `navigator.locks.request()` 排他制御を薄い JS グルーで組み込み — 未着手
    - [ ] T943.1.3 [中][テスト] ロック競合時の待機・タイムアウト・非対応環境フォールバックの単体テストを追加 — 未着手
  - [ ] T943.2 [中][UI][テスト] `BroadcastChannel` タブ間同期と二重ロード OOM 防止 — 未着手
    - [ ] T943.2.1 [中][UI] 別タブでのモデル保存・削除・会話更新をリアルタイム反映する `BroadcastChannel` 通知を実装 — 未着手
    - [ ] T943.2.2 [中][UI] 他タブで大型モデル推論中（アクティブリース保持中）の警告表示と安全アンロード誘導を実装 — 未着手
    - [ ] T943.2.3 [中][テスト] 2 コンテキスト同時書き込み・同時ロードを模擬した Playwright E2E テストを追加 — 未着手
- [ ] T944 [中][Python][エージェント] 汎用 Tool Calling / Function Calling プロトコルとマルチターンツール実行ループの Python 正本実装 — 未着手
  - [ ] T944.1 [中][Python] モデル系列別ツール呼び出しパーサ＆フォーマッタ（`src/python/engine/tool_calling.py`） — 未着手
    - [ ] T944.1.1 [中][Python] Qwen2.5/Qwen3（`<tool_call>`）・Llama 3.2/3.3（`<|python_tag|>`）・Gemma/Phi 系のツール定義フォーマットを `src/python/engine/tool_calling.py` に実装 — 未着手
    - [ ] T944.1.2 [中][Python] ストリーミング／完了出力からの構造化ツール呼び出しパーサを実装 — 未着手
    - [ ] T944.1.3 [中][Python] `T916` と連携したツール引数 JSON Schema 検証・自動リトライ制御と `pytest` 網羅テストを追加 — 未着手
  - [ ] T944.2 [中][Python][UI] ローカルツールレジストリ・安全実行ループ・UI 統合 — 未着手
    - [ ] T944.2.1 [中][Python] OpenAI `tools` / `tool_choice` 互換スキーマで Python／JS ツールを登録・ディスパッチするマルチターン実行ループを実装 — 未着手
    - [ ] T944.2.2 [中][UI] 組み込み安全ツール（計算・日時・OPFS 文書検索）とチャット UI でのツール呼び出し引数／結果の折りたたみ表示を追加 — 未着手
    - [ ] T944.2.3 [中][テスト] マルチターンツール呼び出し・最大反復上限・失敗時安全復帰の E2E テストを追加 — 未着手
- [ ] T945 [低][マルチモーダル][Python] Gemma 4 Audio Tower 等に向けたブラウザ音声入力（PCM／メルスペクトログラム）パイプライン — 未着手
  - [ ] T945.1 [低][Python] Python 音声前処理とモデル変換対応 — 未着手
    - [ ] T945.1.1 [低][Python] 16 kHz モノラル PCM リサンプリングと対数メルスペクトログラム変換を NumPy（`src/python/engine/audio.py`）に実装 — 未着手
    - [ ] T945.1.2 [低][Python] `convert/families/gemma4.py` の Audio Tower 重み変換・メタデータ出力を実装 — 未着手
    - [ ] T945.1.3 [低][テスト] 合成正弦波・音声フィクスチャによるメル特徴量・Audio Tower 参照一致 `pytest` を追加 — 未着手
  - [ ] T945.2 [低][UI][テスト] ブラウザ音声取り込み（ファイル・マイク）と推論接続 — 未着手
    - [ ] T945.2.1 [低][UI] Web Audio API（`AudioContext.decodeAudioData`・マイク録音）で `.wav`/`.mp3`/`.webm` を Float32 PCM 化し Worker へ転送する薄いグルーを実装 — 未着手
    - [ ] T945.2.2 [低][UI] 音声長さ上限ガード・波形プレビュー・チャット添付 UI を実装 — 未着手
    - [ ] T945.2.3 [低][テスト] 音声添付・長さ超過拒否・推論接続の単体／統合テストを追加 — 未着手
- [ ] T946 [中][品質][Python] Python 単体テスト未網羅モジュール（33 本）のカバレッジ補完とブランチカバレッジ閾値ゲート導入 — 未着手
  - [ ] T946.1 [中][Python] `coverage.py` 計測基盤と未網羅モジュールの棚卸し — 未着手
    - [ ] T946.1.1 [中][Python] `pyproject.toml` に `[tool.coverage.run]` / `[tool.coverage.report]` 設定を追加 — 未着手
    - [ ] T946.1.2 [中][Python] `src/python/` 全体の行・分岐カバレッジ現状レポートを自動算出し未網羅箇所を可視化 — 未着手
    - [ ] T946.1.3 [中][Python] 直接テスト欠落 33 モジュール（`convert/` 12 本・`engine/` 21 本）の優先順位と目標カバレッジ表を策定 — 未着手
  - [ ] T946.2 [中][テスト][CI] 欠落テストの段階追加と CI ラチェットゲート導入 — 未着手
    - [ ] T946.2.1 [中][テスト] `convert/` 未網羅モジュール（`config`/`family`/`gguf_tokenizer`/`grids`/`mlx`/`readers`/`stream`/`vocabulary` 等）の境界値・異常系 `pytest` を追加 — 未着手
    - [ ] T946.2.2 [中][テスト] `engine/` 未網羅モジュール（`decide`/`generation`/`layers`/`layouts`/`model`/`modelforward`/`packing`/`sampler`/`video` 等）の決定論的検証 `pytest` を追加 — 未着手
    - [ ] T946.2.3 [中][CI] 最小カバレッジ下限（ラチェット方式）チェックを CI へ組み込み — 未着手
- [ ] T947 [低][WASM][性能] `kernels/` ビルド最適化（`wasm-opt`・サイズ予算）と `wasm64`（4 GiB 超アドレス空間）自動回帰ハーネス拡充 — 未着手
  - [ ] T947.1 [低][WASM] `kernels/build.py` のサイズ計測と `wasm-opt` 適用検証 — 未着手
    - [ ] T947.1.1 [低][Python] 全出力 `.wasm` / `.so`（標準・relaxed・shared・wasm64）のサイズとセクション構成を出力・予算検査する機能を `kernels/build.py` へ追加 — 未着手
    - [ ] T947.1.2 [低][WASM] `wasm-opt`（SIMD / relaxed SIMD / memory64 フラグ付き）の速度・サイズ効果ベンチを実施 — 未着手
    - [ ] T947.1.3 [低][WASM] `dylink.0` 非破壊・data セクション不在を維持した `wasm-opt` 安全適用を `kernels/build.py` へ組み込み — 未着手
  - [ ] T947.2 [低][WASM][テスト] `wasm64` 境界回帰と AssemblyScript パッチ契約テスト — 未着手
    - [ ] T947.2.1 [低][テスト] `>4 GiB` 仮想オフセット（`BigInt` ポインタ演算）での `mul_mat_vec`・`flash_attn`・`blocks` アドレス計算回帰テストを追加 — 未着手
    - [ ] T947.2.2 [低][テスト] AssemblyScript 更新時に `kernels/wasm64.ts` の `afterParse` / `afterCompile` パッチ破損を即検知する契約テストを追加 — 未着手
    - [ ] T947.2.3 [低][CI] `wasm64` 境界テストとバイナリサイズ予算チェックを CI へ編入 — 未着手
- [ ] T948 [中][UX][Python] ローカル `.gguf`／HF モデルフォルダのブラウザ直接読込（File System Access API）とカスタム HF ミラー対応 — 未着手
  - [ ] T948.1 [中][Python][UI] ローカル `.gguf` 単体／モデルフォルダ直接読込パイプライン — 未着手
    - [ ] T948.1.1 [中][UI] ファイルドロップ・`showDirectoryPicker`・`<input webkitdirectory>` フォールバックのローカル選択 UI を実装 — 未着手
    - [ ] T948.1.2 [中][Python] `src/python/convert/sources.py` へローカル File/Blob ストリームソースを追加 — 未着手
    - [ ] T948.1.3 [中][Worker] ローカル `.gguf`・HF フォルダを OPFS へ直接変換・保存する経路と進捗表示を実装 — 未着手
  - [ ] T948.2 [低][Python][設定] カスタム HF ミラー（`?hf_endpoint=` / 設定欄）と安全検証 — 未着手
    - [ ] T948.2.1 [低][Python] 許可スキーム（`https://`・`http://localhost`）検証付きのミラー URL 解決ロジックを Python 正本で実装 — 未着手
    - [ ] T948.2.2 [低][UI] `?hf_endpoint=` URL パラメータおよび設定欄のミラー指定 UI を追加 — 未着手
    - [ ] T948.2.3 [低][テスト] ローカル `.gguf`・フォルダ読込およびミラー URL 解決（不正スキーム拒否含む）の単体・E2E テストを追加 — 未着手
- [ ] T949 [低][UX][Python] チャットメッセージの編集・再生成・会話分岐（ブランチ切替）とシステムプロンプトテンプレート集 — 未着手
  - [ ] T949.1 [低][Python] 会話ツリー（ブランチ）モデルとシリアライズの Python 正本実装 — 未着手
    - [ ] T949.1.1 [低][Python] 親子ノード ID を持つ会話分岐データ構造とアクティブパス復元を Python 正本で実装 — 未着手
    - [ ] T949.1.2 [低][Python] ブランチ切替時の Prefix KV 巻き戻し整合と JSON シリアライズを実装 — 未着手
    - [ ] T949.1.3 [低][テスト] 分岐追加・編集・切替・JSON 往復の `pytest` 単体テストを追加 — 未着手
  - [ ] T949.2 [低][UI] 編集・再生成・ブランチ切替 UI とシステムプロンプトテンプレート管理 — 未着手
    - [ ] T949.2.1 [低][UI] メッセージ単位の編集・再生成・ブランチ切替（`< 1/2 >`）コントロールをチャット UI へ追加 — 未着手
    - [ ] T949.2.2 [低][UI] 翻訳・要約・コードレビュー等のシステムプロンプトテンプレート保存・切替 UI を追加 — 未着手
    - [ ] T949.2.3 [低][テスト] 編集再生成・ブランチ切替・テンプレート適用の Playwright E2E を追加 — 未着手
- [ ] T950 [低][API][埋め込み] 外部静的サイト埋め込み用 Web Component（`<pyodide-llm-chat>`）と `iframe` / `postMessage` 安全ブリッジ — 未着手
  - [ ] T950.1 [低][API] `<pyodide-llm-chat>` Web Component と Shadow DOM スタイル隔離 — 未着手
    - [ ] T950.1.1 [低][UI] 属性（`model`・`system-prompt`・`theme`・`max-tokens`）で設定できる軽量 `<pyodide-llm-chat>` Custom Element と Shadow DOM を実装 — 未着手
    - [ ] T950.1.2 [低][ビルド] 外部サイト向けの単一 ESM バンドル出力設定を整備 — 未着手
    - [ ] T950.1.3 [低][ドキュメント] 埋め込みサンプルページと導入ガイドを整備 — 未着手
  - [ ] T950.2 [低][セキュリティ] `iframe` + `postMessage` オリジン検証付き通信ブリッジ — 未着手
    - [ ] T950.2.1 [低][セキュリティ] 親ページが COI 非対応でも分離動作できるよう、厳格な `event.origin` 検証付き `postMessage` ブリッジを実装 — 未着手
    - [ ] T950.2.2 [低][Python] `postMessage` の構造化メッセージ契約（要求・ストリーミング・中断・エラー）を Python 正本で定義 — 未着手
    - [ ] T950.2.3 [低][テスト] 許可外オリジン拒否・ストリーミング応答・中断の Playwright E2E テストを追加 — 未着手
- [ ] T951 [低][WebGPU][性能] WebGPU 共通 `GPUPipelineLayout` 共有と初回起動パイプライン並列コンパイル最適化（モバイルコールドスタート短縮） — 未着手
  - [ ] T951.1 [低][WebGPU] バインドグループレイアウト整理と共通 `GPUPipelineLayout` 導入 — 未着手
    - [ ] T951.1.1 [低][Python] 共通バインドグループ構成（重み・活性・uniform・KV）のレイアウト定義を Python 静的メタ表（`T969` 連携）で整理 — 未着手
    - [ ] T951.1.2 [低][WebGPU] `device.createPipelineLayout` の共有化を `src/runtime/gpu/` へ導入 — 未着手
    - [ ] T951.1.3 [低][WebGPU] モデル起動時の `createComputePipelineAsync` 並列コンパイルキューを実装 — 未着手
  - [ ] T951.2 [低][ベンチマーク][実機] パイプライン初期化時間の計測追加と回帰検証 — 未着手
    - [ ] T951.2.1 [低][ベンチマーク] GPU モデル起動時のシェーダコンパイル・パイプライン生成時間（ms）を計測・出力する指標を追加 — 未着手
    - [ ] T951.2.2 [低][CI] Dawn CI で `createPipelineLayout` 共有後の全シェーダ数値一致を検証 — 未着手
    - [ ] T951.2.3 [低][実機] iPhone Safari・Android 実機でコールドスタート短縮効果（ms）を実測記録 — 未着手
- [ ] T952 [低][UI][品質] `src/styles/`（1,166 行・`picker.css` 893 行）の責務分割・Biome CSS リント編入・モバイル幅はみ出し回帰検証 — 未着手
  - [ ] T952.1 [低][UI][整理] `picker.css` のコンポーネント別分割と Biome CSS リント有効化 — 未着手
    - [ ] T952.1.1 [低][UI] `src/styles/picker.css`（893 行）をカード・フィルタ・詳細・モーダル・共通 CSS カスタムプロパティへ分割 — 未着手
    - [ ] T952.1.2 [低][UI] 4 CSS ファイル間の重複ルール・未使用セレクタを整理 — 未着手
    - [ ] T952.1.3 [低][CI] `biome.json` に `src/styles/**/*.css` を追加し構文・重複プロパティ・未知単位を CI で自動検査 — 未着手
  - [ ] T952.2 [低][テスト] モバイル画面幅（375px / 390px）の横スクロール・はみ出し自動検査 — 未着手
    - [ ] T952.2.1 [低][テスト] チャット・モデルピッカー・`/benchmark/`・`/decide/` の 375px / 390px 幅で `scrollWidth <= clientWidth` を検証する Playwright テストを追加 — 未着手
    - [ ] T952.2.2 [低][テスト] ダークモード／ライトモード切替時のコントラスト比・視認性回帰チェックを追加 — 未着手
    - [ ] T952.2.3 [低][CI] モバイル幅はみ出し検証をブラウザ CI へ編入 — 未着手
- [ ] T953 [高][信頼性][モバイル] モバイル実用耐障害性強化（`navigator.storage.persist()`・変換中 Wake Lock・`device.lost` 自動復帰） — 未着手
  - [ ] T953.1 [高][OPFS][モバイル] OPFS 永続化要求とダウンロード／変換中 Wake Lock 保護 — 未着手
    - [ ] T953.1.1 [高][OPFS] 初回モデル保存時に `navigator.storage.persist()` を要求し、永続化状態と残容量をストレージ UI に表示 — 未着手
    - [ ] T953.1.2 [高][モバイル] チャット画面のダウンロード・変換・長文生成中に Screen Wake Lock（`navigator.wakeLock`）を保持する管理ラッパを実装 — 未着手
    - [ ] T953.1.3 [高][モバイル] `visibilitychange` 復帰時の Wake Lock 自動再取得と非対応ブラウザ安全フォールバックを実装 — 未着手
  - [ ] T953.2 [高][WebGPU] バックグラウンド遷移・WebGPU `device.lost` からの自動復帰 — 未着手
    - [ ] T953.2.1 [高][WebGPU] `device.lost` 発火時に Worker 側で WebGPU デバイスを再取得しモデルバッファを再構築する復帰経路を実装 — 未着手
    - [ ] T953.2.2 [高][WebGPU] 再取得不能時に CPU 推論へ安全フォールバックしユーザーへ通知する経路を実装 — 未着手
    - [ ] T953.2.3 [高][テスト] `device.lost` 擬似発火・復帰と Wake Lock 解放を検証する単体／Playwright テストを追加 — 未着手
- [ ] T954 [中][Python][機能] `/decide/` ページの実推論接続（`engine/decide.py` 実評価・JSONL 一括評価・CSV/JSON 書き出し） — 未着手
  - [ ] T954.1 [中][Python][Worker] `/decide/` から `engine/decide.py` への実推論パイプライン接続 — 未着手
    - [ ] T954.1.1 [中][Python] Worker 経由で `evaluate_decision()`（`JointSchemaHead` / `PointerHead`）を呼び出すメッセージ契約を整備 — 未着手
    - [ ] T954.1.2 [中][UI] `/decide/` ページへモデル読込状態・温度調整・実推論トリガを実装 — 未着手
    - [ ] T954.1.3 [中][UI] 各選択肢の確率分布バー・確信度・推論レイテンシ表示を実装 — 未着手
  - [ ] T954.2 [低][Python][UX] JSONL 一括評価と CSV / JSON 書き出し — 未着手
    - [ ] T954.2.1 [低][Python] 複数レコードを含む JSONL を連続評価して集計（分布・平均確信度・レイテンシ）する処理を Python 正本で実装 — 未着手
    - [ ] T954.2.2 [低][UI] 評価結果の CSV / JSON ダウンロード出力機能を実装 — 未着手
    - [ ] T954.2.3 [低][テスト] `/decide/` 実推論・JSONL 一括評価・書き出しの契約・E2E テストを追加 — 未着手
- [ ] T955 [中][Python][翻訳] 構造化ドキュメント翻訳（Markdown 構造保護・`.srt`/`.vtt` 字幕・`.json`/`.po` i18n・用語集適用） — 未着手
  - [ ] T955.1 [中][Python] 構造保護パーサ＆再構成器（`src/python/engine/structured_doc.py`） — 未着手
    - [ ] T955.1.1 [中][Python] Markdown（コードブロック・インラインコード・フロントマター・リンク URL 保護）の抽出・再構成を `src/python/engine/structured_doc.py` に実装 — 未着手
    - [ ] T955.1.2 [中][Python] `.srt`/`.vtt` 字幕のタイムコード・キュー番号保持翻訳と `.json`/`.po` i18n キー＆プレースホルダ保護を実装 — 未着手
    - [ ] T955.1.3 [中][Python] 用語集（CSV/TSV）の事前置換／プロンプト注入による訳語統一機能を実装 — 未着手
  - [ ] T955.2 [低][UI][テスト] 構造化ファイル翻訳 UI とラウンドトリップ検証 — 未着手
    - [ ] T955.2.1 [低][UI] 構造化ファイルのドロップ読込・原文／訳文対比プレビュー UI を実装 — 未着手
    - [ ] T955.2.2 [低][UI] 翻訳済み構造化ファイルの形式保持ダウンロードと用語集ファイル指定導線を追加 — 未着手
    - [ ] T955.2.3 [低][テスト] Markdown・`.srt`・`.vtt`・`.json`・`.po` の構造破壊ゼロを検証する `pytest` スイートを追加 — 未着手
- [ ] T956 [中][Python][量子化] 汎用 FP8（E4M3 ブロック量子化）・AWQ / GPTQ 4-bit `safetensors` チェックポイントの Python 変換対応 — 未着手
  - [ ] T956.1 [中][Python] 汎用 FP8 E4M3 ブロック量子化ローダの実装 — 未着手
    - [ ] T956.1.1 [中][Python] `weight_scale_inv` を伴う FP8 E4M3（per-tensor / 128×128 ブロック）の NumPy 逆量子化を `src/python/convert/fp8.py` に実装 — 未着手
    - [ ] T956.1.2 [中][Python] FP8 チェックポイントから Q4_K / int8 / MXFP4 へのストリーミング再パック変換を実装 — 未着手
    - [ ] T956.1.3 [中][テスト] 小規模 FP8 テストテンソルによる数値一致・ストリーミング変換 `pytest` を追加 — 未着手
  - [ ] T956.2 [中][Python] AWQ / GPTQ 4-bit `safetensors` 変換対応 — 未着手
    - [ ] T956.2.1 [中][Python] AWQ / GPTQ 4-bit int32 パック（`qweight`・`qzeros`・`scales`）のアンパックを `src/python/convert/awq_gptq.py` に実装 — 未着手
    - [ ] T956.2.2 [中][Python] グループサイズ別（g128 / g64）・`desc_act` 対応の再パック変換を実装 — 未着手
    - [ ] T956.2.3 [中][テスト] 合成 AWQ / GPTQ チェックポイントに対する変換・推論一致 `pytest` を追加 — 未着手
- [ ] T957 [低][アーキテクチャ][推論] DeepSeek 系 Multi-Head Latent Attention（MLA）層の Python 変換・推論・圧縮 KV キャッシュ対応 — 未着手
  - [ ] T957.1 [低][Python] MLA 層定義・変換・NumPy 参照実装 — 未着手
    - [ ] T957.1.1 [低][Python] `schema/families.json` と `src/python/convert/families/deepseek_mla.py` に `kv_a_proj_with_mqa`・`kv_b_proj`・decoupled RoPE の変換を追加 — 未着手
    - [ ] T957.1.2 [低][Python] 圧縮潜在 KV キャッシュを用いた MLA 推論参照実装を `src/python/engine/mla.py` に実装 — 未着手
    - [ ] T957.1.3 [低][テスト] 小規模ダミー MLA モデルでの参照数値一致 `pytest` を追加 — 未着手
  - [ ] T957.2 [低][WASM][WebGPU] MLA 推論カーネル統合とメモリ削減効果計測 — 未着手
    - [ ] T957.2.1 [低][WASM] 既存 WASM SIMD GEMV / FlashAttention カーネルへ MLA 低ランク投影・圧縮 KV 読み出しを接続 — 未着手
    - [ ] T957.2.2 [低][WebGPU] WebGPU Attention パスへ MLA 圧縮 KV 読み出し対応を追加 — 未着手
    - [ ] T957.2.3 [低][テスト] GQA 対比の KV メモリ削減率と参照数値一致を自動検証 — 未着手
- [ ] T958 [低][音声][Python] 完全オフライン音声文字起こし（Whisper / Moonshine Encoder-Decoder ASR）の Python 変換・推論・字幕生成対応 — 未着手
  - [ ] T958.1 [低][Python] Whisper / Moonshine 変換器と Encoder-Decoder ASR 推論エンジン — 未着手
    - [ ] T958.1.1 [低][Python] Whisper / Moonshine 重み変換器（`convert/families/whisper.py`）と対数メル入力前処理を実装 — 未着手
    - [ ] T958.1.2 [低][Python] Audio Encoder・Cross-Attention Decoder・タイムスタンプトークン復号を `src/python/engine/asr.py` に実装 — 未着手
    - [ ] T958.1.3 [低][テスト] 合成音声／短尺フィクスチャでの文字起こし・タイムスタンプ精度を `pytest` で検証 — 未着手
  - [ ] T958.2 [低][UX] ブラウザ録音・音声ファイル文字起こしと `.srt`/`.vtt` 書き出し — 未着手
    - [ ] T958.2.1 [低][UI] 音声ファイルドロップ／マイク録音からオフライン文字起こしを実行する UI を実装 — 未着手
    - [ ] T958.2.2 [低][UI] タイムスタンプ付きテキスト表示と `.srt`/`.vtt` 字幕書き出しを実装 — 未着手
    - [ ] T958.2.3 [低][連携] 生成した `.srt`/`.vtt` を `T955`（構造化ドキュメント翻訳）へ引き渡す連携導線とテストを追加 — 未着手
- [ ] T959 [中][Python][推論] Python サンプラ拡充（`logit_bias`・`frequency_penalty`・複数停止文字列 `stop`・Mirostat v2・XTC） — 未着手
  - [ ] T959.1 [中][Python] `src/python/engine/sampler.py` への新サンプリング制御追加 — 未着手
    - [ ] T959.1.1 [中][Python] `logit_bias`（トークン ID 指定加減算）と `frequency_penalty` を `src/python/engine/sampler.py` に実装 — 未着手
    - [ ] T959.1.2 [中][Python] マルチトークン停止文字列（`stop`）のストリーミング安全バッファ判定を実装 — 未着手
    - [ ] T959.1.3 [低][Python] Mirostat v2（適応ターゲットエントロピー制御）と XTC（Exclude Top Choices）サンプラを実装 — 未着手
  - [ ] T959.2 [低][UI][テスト] 詳細設定 UI・API パラメータ接続と決定論的テスト — 未着手
    - [ ] T959.2.1 [低][UI] チャット設定欄および URL／API オプションへ停止文字列・`frequency_penalty`・Mirostat v2 指定を追加 — 未着手
    - [ ] T959.2.2 [低][テスト] 固定ロジット入力での全サンプラ挙動（`logit_bias`・`frequency`・Mirostat・XTC）の `pytest` 網羅テストを追加 — 未着手
    - [ ] T959.2.3 [低][テスト] ストリーミング停止文字列の分割境界・誤検出ゼロを `pytest` で検証 — 未着手
- [ ] T960 [低][アーキテクチャ][Python] Llama 4（iRoPE・Chunked Attention・MoE Shared Expert）の Python 変換・推論対応 — 未着手
  - [ ] T960.1 [低][Python] Llama 4 スキーマ登録と変換器実装 — 未着手
    - [ ] T960.1.1 [低][Python] `schema/families.json` と `src/python/convert/families/llama4.py` に iRoPE（NoPE 層フラグ）・Chunked Attention 変換を追加 — 未着手
    - [ ] T960.1.2 [低][Python] Shared Expert + Routed MoE 重み変換とテンソル配置を追加 — 未着手
    - [ ] T960.1.3 [低][Python] `engine/layers.py` へ NoPE 層・温度スケーリング Attention・Shared+Routed MoE 合算経路を実装 — 未着手
  - [ ] T960.2 [低][テスト] 小規模合成 Llama 4 チェックポイントによる参照一致検証 — 未着手
    - [ ] T960.2.1 [低][テスト] 小規模合成 Llama 4 チェックポイントによる変換→NumPy 推論 `pytest` を追加 — 未着手
    - [ ] T960.2.2 [低][テスト] WASM / WebGPU 推論の数値一致契約テストを追加 — 未着手
    - [ ] T960.2.3 [低][ドキュメント] `docs/notes/adding/family.md` と対応家族表を更新 — 未着手
- [ ] T961 [低][アーキテクチャ][Python] 定数メモリ RNN アーキテクチャ（RWKV-7 Goose）の Python 変換・推論対応 — 未着手
  - [ ] T961.1 [低][Python] RWKV-7 変換器と状態遷移 NumPy 参照実装 — 未着手
    - [ ] T961.1.1 [低][Python] `schema/families.json` と `src/python/convert/families/rwkv7.py` に RWKV-7 重み変換・状態レイアウト定義を追加 — 未着手
    - [ ] T961.1.2 [低][Python] 時間混合（Generalized Delta Rule 状態更新）とチャネル混合を `src/python/engine/rwkv7.py` に実装 — 未着手
    - [ ] T961.1.3 [低][テスト] 小規模ダミー RWKV-7 モデルの参照数値一致 `pytest` を追加 — 未着手
  - [ ] T961.2 [低][WASM][テスト] 状態更新カーネル統合と長文メモリ一定性検証 — 未着手
    - [ ] T961.2.1 [低][WASM] `kernels/kernel/stateful.ts` の状態更新カーネルへ RWKV-7 ステップを統合 — 未着手
    - [ ] T961.2.2 [低][テスト] 4,096 トークン超の連続生成で追加 KV メモリ増加が 0 であることを自動検証 — 未着手
    - [ ] T961.2.3 [低][ベンチマーク] 長文生成時の定数メモリ・tok/s 推移を計測し Transformer 系と比較記録 — 未着手
- [ ] T962 [低][Python][量子化] Python 正本による重要度行列（`imatrix`）キャリブレーション量子化 — 未着手
  - [ ] T962.1 [低][Python] キャリブレーション活性統計収集と `imatrix` 保存形式 — 未着手
    - [ ] T962.1.1 [低][Python] キャリブレーションコーパスから各線形層入力の二乗平均（$E[x^2]$）を集計・保存する `scripts/calc_imatrix.py` を実装 — 未着手
    - [ ] T962.1.2 [低][Python] `llama.cpp` 互換 `.imatrix` バイナリの読み込みパーサを実装 — 未着手
    - [ ] T962.1.3 [低][テスト] 合成アクティベーションとダミー `.imatrix` バイナリの読込・集計 `pytest` を追加 — 未着手
  - [ ] T962.2 [低][Python][評価] `imatrix` 重み付き量子化の組み込みと品質改善計測 — 未着手
    - [ ] T962.2.1 [低][Python] `scripts/quantize.py`・`src/python/convert/superblocks.py` に重要度重み付きスケール最適化オプションを追加 — 未着手
    - [ ] T962.2.2 [低][テスト] `imatrix` 重み適用後の量子化・逆量子化整合 `pytest` を追加 — 未着手
    - [ ] T962.2.3 [低][評価] `T923` 品質回帰ベンチで `imatrix` 有無の Perplexity・日本語タスク改善幅を計測・記録 — 未着手
- [ ] T963 [低][Python][検索] ローカル RAG 精度向上（Python BM25＋ベクトル Hybrid 検索 RRF と軽量 Cross-Encoder Reranker） — 未着手
  - [ ] T963.1 [低][Python] Python BM25 インデックスと Reciprocal Rank Fusion（RRF） — 未着手
    - [ ] T963.1.1 [低][Python] 日本語文字 N-gram・英語空白トークン対応の軽量 BM25 検索器を `src/python/engine/rag_hybrid.py` に実装 — 未着手
    - [ ] T963.1.2 [低][Python] BM25 と密ベクトル検索の Reciprocal Rank Fusion（RRF）統合ロジックを実装 — 未着手
    - [ ] T963.1.3 [低][テスト] 日本語・英語混在文書セットで単一ベクトル検索対比の MRR / Recall@5 向上を `pytest` で検証 — 未着手
  - [ ] T963.2 [低][Python] 軽量 Cross-Encoder Reranker（`bge-reranker` / `jina-reranker` 系）対応 — 未着手
    - [ ] T963.2.1 [低][Python] 軽量 Cross-Encoder Reranker（`bge-reranker` / `jina-reranker` 系）のスコア算出・上位 K 件再順位付けを Python で実装 — 未着手
    - [ ] T963.2.2 [低][UI] RAG 設定で「ベクトルのみ / Hybrid (BM25+Vector) / Reranker 有効」を切替可能にする — 未着手
    - [ ] T963.2.3 [低][テスト] Reranker 有効時の順位改善・遅延予算を `pytest` で検証 — 未着手
- [ ] T964 [低][Python][エコシステム] Model Context Protocol（MCP）連携（ローカル推論・翻訳の MCP サーバ公開と CLI 側 MCP ツール接続） — 未着手
  - [ ] T964.1 [低][Python] `pyodide-llm` ローカル MCP サーバ（stdio）実装 — 未着手
    - [ ] T964.1.1 [低][Python] JSON-RPC 2.0 over stdio の軽量 MCP サーバ骨格（`python -m pyodide_llm.mcp`）を実装 — 未着手
    - [ ] T964.1.2 [低][Python] `generate`・`translate`・`embed`・`decide` を MCP ツールとして登録・公開 — 未着手
    - [ ] T964.1.3 [低][テスト] MCP `initialize` / `tools/list` / `tools/call` 往復の `pytest` 契約テストを追加 — 未着手
  - [ ] T964.2 [低][Python] CLI 側からの外部 MCP ツールサーバ接続 — 未着手
    - [ ] T964.2.1 [低][Python] 外部 MCP サーバへ接続しツール一覧を `T944`（Tool Calling）スキーマへ変換するクライアントを実装 — 未着手
    - [ ] T964.2.2 [低][テスト] モック MCP サーバを用いた CLI 側ツール呼び出し往復 `pytest` を追加 — 未着手
    - [ ] T964.2.3 [低][ドキュメント] MCP 連携設定例とセキュリティ境界（許可ツール明示）をドキュメント化 — 未着手
- [ ] T965 [低][信頼性][サポート] プライバシー保護付き 1 クリック診断レポート（端末・WebGPU・OPFS・エラーログ JSON）書き出し — 未着手
  - [ ] T965.1 [低][Python][ランタイム] 匿名化診断スキーマ定義とリングバッファ収集 — 未着手
    - [ ] T965.1.1 [低][Python] 診断 JSON スキーマ（UA・COI・WASM・WebGPU limits・OPFS・モデル ID・直近エラー 50 件）を Python 正本で定義 — 未着手
    - [ ] T965.1.2 [低][Python] プロンプト本文・HF トークン・ローカルパスを自動除外／マスクする匿名化フィルタを実装 — 未着手
    - [ ] T965.1.3 [低][ランタイム] Worker／UI の非致命エラーと初期化タイムラインを軽量リングバッファへ記録 — 未着手
  - [ ] T965.2 [低][UI][テスト] 1 クリックコピー／JSON ダウンロード UI と個人情報混入防止テスト — 未着手
    - [ ] T965.2.1 [低][UI] 設定パネルおよびエラーバナーに「診断レポートをコピー／JSON 保存」ボタンを追加 — 未着手
    - [ ] T965.2.2 [低][テスト] 出力 JSON にユーザー発話・HF トークン・ローカルパスが絶対に含まれないことを検証する回帰テストを追加 — 未着手
    - [ ] T965.2.3 [低][テスト] エラー発生時リングバッファ採取→匿名化→JSON 出力の E2E 検証を追加 — 未着手
- [ ] T966 [終盤][Python優先][設計] 全コードベース棚卸し・Python／WASM・WGSL・TS 境界明文化とドキュメント整合 — 未着手
  - [ ] T966.1 [終盤][監査] 全 TS ファイルのホットパス／非ホットパス分類と境界明文化 — 未着手
    - [ ] T966.1.1 [終盤][監査] `src/`・`scripts/`・`tests/` の全 TS ファイルと `src/python/` の重複・速度影響一覧を作成 — 未着手
    - [ ] T966.1.2 [終盤][設計] Python 正本領域と WASM/WGSL/最小 TS 領域の境界ルールを `AGENTS.md`・`docs/architecture.md` へ明文化 — 未着手
    - [ ] T966.1.3 [終盤][テスト] 境界ルール違反（重複非ホットパス TS 新設）を検知する静的チェック仕様を策定 — 未着手
  - [ ] T966.2 [終盤][Python][整合] `/decide/` ロジックの `decide.py` 正本化とドキュメント整合 — 未着手
    - [ ] T966.2.1 [終盤][Python] `src/page/decide.tsx`（198 行）のプロンプト構築・結果パース・検証ロジックを `src/python/engine/decide.py` 正本へ移行 — 未着手
    - [ ] T966.2.2 [終盤][整理] `src/page/decide.tsx` を描画専用コンポーネントへ縮退し `pytest`・UI 契約テストを通過確認 — 未着手
    - [ ] T966.2.3 [終盤][ドキュメント] `README.md`・`docs/architecture.md`・`docs/performance.md`・`docs/webgpu.md` の「Pyodide-zero」前提表現を Python 優先方針へ整合更新 — 未着手
- [ ] T967 [終盤][Python][変換・翻訳・トークナイザ] 変換・翻訳・文書処理・トークナイザの Python 正本一本化（約 3,258 行の重複 TS 削減） — 未着手
  - [ ] T967.1 [終盤][Python] 変換器（`src/runtime/convert/` 1,224 行）の Python 正本一本化 — 未着手
    - [ ] T967.1.1 [終盤][Python] `gguf-reader.ts`（426 行）を `src/python/convert/gguf.py` 正本へ一本化し重複 TS を撤去 — 未着手
    - [ ] T967.1.2 [終盤][Python] `native-converter.ts`・`stream-writer.ts`（798 行）を `src/python/convert/stream.py`・`conduct.py` 正本へ一本化し重複 TS を撤去 — 未着手
    - [ ] T967.1.3 [終盤][テスト] `native-converter-check.ts`・`gguf-reader-check.ts`・`stream-writer-check.ts` と `pytest` を Python 正本構成へ整合化 — 未着手
  - [ ] T967.2 [終盤][Python] 翻訳・文書処理（`translate-native.ts` 785 行）の Python 正本一本化 — 未着手
    - [ ] T967.2.1 [終盤][Python] `src/runtime/translate-native.ts`（785 行）の文書分割・再翻訳制御を `document.py`・`translating.py`・`pfml.py` 正本へ一本化 — 未着手
    - [ ] T967.2.2 [終盤][整理] 重複 TS 実装 `translate-native.ts` を撤去し Worker 呼び出しを Python 正本へ統一 — 未着手
    - [ ] T967.2.3 [終盤][テスト] `translate-native-check.ts` と翻訳 E2E・`pytest` を Python 正本構成へ整合化 — 未着手
  - [ ] T967.3 [終盤][Python] トークナイザ群（`tokenizer-*.ts` 1,249 行）の Python 正本一本化 — 未着手
    - [ ] T967.3.1 [終盤][Python] `tokenizer-bin.ts`・`tokenizer-bytebpe.ts`（638 行）を `src/python/engine/tokenizer.py` 正本へ一本化し重複 TS を撤去 — 未着手
    - [ ] T967.3.2 [終盤][Python] `tokenizer-unigram.ts`（611 行）を `src/python/engine/tokenizer.py`・`tokenizer_sp.py` 正本へ一本化し重複 TS を撤去 — 未着手
    - [ ] T967.3.3 [終盤][テスト] `bytebpe-tokenizer-check.ts`・`unigram-tokenizer-check.ts` と `pytest` を Python 正本構成へ整合化 — 未着手
- [ ] T968 [終盤][Python][ランタイム] チェックポイント解析・起動制御・`forward/` プランニング＆純 JS フォールバック・`worker/` 制御の Python 正本化（約 6,584 行） — 未着手
  - [ ] T968.1 [終盤][Python] チェックポイント解析・モデル起動制御・Jinja テンプレート（1,852 行）の Python 正本一本化 — 未着手
    - [ ] T968.1.1 [終盤][Python] `checkpoint-dtype.ts`（213 行）・`checkpoint-layout.ts`（598 行）を `src/python/engine/`（`checkpoint.py`・`dtypes.py`・`layout.py`・`layouts.py`）正本へ統一 — 未着手
    - [ ] T968.1.2 [終盤][Python] `native-llama.ts`・`native-core.ts`・`pyodide-optional.ts`・`jinja.ts`・`worker/native.ts`・`worker/template.ts`（1,041 行）を `model.py`・`generation.py`・`sampler.py`・`convert/template.py` 正本へ統一 — 未着手
    - [ ] T968.1.3 [終盤][テスト] `native-*`・`pyodide-optional`・`jinja` 契約テストとブラウザ E2E を Python 正本構成へ更新 — 未着手
  - [ ] T968.2 [終盤][Python] `src/runtime/forward/` ロード時プランニング・メモリ計算・GPU 適合判定（13 ファイル 1,724 行）の Python 正本化 — 未着手
    - [ ] T968.2.1 [終盤][Python] メモリ見積り・アーキテクチャ定義・サイズ計算（`memory.ts`・`architectures.ts`・`sizes.ts`・`kinds.ts`・`perlayer.ts`）を `plan.py`・`layout.py`・`modelsetup.py` へ統合 — 未着手
    - [ ] T968.2.2 [終盤][Python] GPU 適合判定・経路選択・スキップ理由生成（`gpufit.ts`・`aloneplan.ts`・`choice.ts`・`backend.ts`・`reasons.ts`・`paths.ts`・`pairs.ts`・`blocks.ts`）を Python 正本へ統合 — 未着手
    - [ ] T968.2.3 [終盤][テスト] `tests/runtime/`・`plan-keys-check.ts`・`reasons-check.ts` を Python プラン正本構成へ整合化 — 未着手
  - [ ] T968.3 [終盤][Python] `src/runtime/forward/` 新アーキテクチャ純 JS フォールバック群（1,008 行）の Python 正本統一 — 未着手
    - [ ] T968.3.1 [終盤][Python] `ergo.ts`・`gated-residual.ts`・`ngram-ple.ts`・`sparse-attn.ts` の純 JS フォールバックを `ergo_ops.py`・`gated_residual.py`・`ngram_ple.py`・`sparse_attn.py` 正本へ統一 — 未着手
    - [ ] T968.3.2 [終盤][Python] `expert-cache.ts`・`tensors.ts` のインデックス・レイアウト管理を `expert_index.py`・`tensors.py` へ寄せ TS 側は OPFS 読出と WASM/WebGPU 渡しのみへ簡素化 — 未着手
    - [ ] T968.3.3 [終盤][テスト] `extensions-dispatch-check`・`expert-cache-tuning-check`・`opfs-moe-offload-check`・`tensors-check` を整合化 — 未着手
  - [ ] T968.4 [終盤][Python][Worker] `src/runtime/worker/` の非ホットパス制御・オーケストレーション（約 2,000 行）の Python 側寄せ — 未着手
    - [ ] T968.4.1 [終盤][Python] 変換進行・拡張メタ復元・重み配置判断（`convert.ts`・`conduct.ts`・`extensions.ts`・`alone.ts`・`weights.ts`）の判断ロジックを `src/python/` へ集約 — 未着手
    - [ ] T968.4.2 [終盤][Python] `worker/vision.ts`（404 行）の `mmproj` メタ解析・前処理制御を `mmproj.py`・`video.py` へ寄せ Worker TS は fetch/Cache/WebGPU 接着のみへ縮退 — 未着手
    - [ ] T968.4.3 [終盤][テスト] `tests/worker/`・`tests/worker-sink/` の契約テストを薄い Worker 接着構成へ更新 — 未着手
- [ ] T969 [終盤][Python][WGSL・GPU] `src/runtime/shaders/` WGSL コード生成器（6,980 行）・`gpu/` 静的メタ表（541 行）・CPU 検算群（1,364 行）の Python 化 — 未着手
  - [ ] T969.1 [終盤][Python][WGSL] `src/runtime/shaders/` WGSL コード生成器（27 ファイル 6,980 行）の Python 化 — 未着手
    - [ ] T969.1.1 [終盤][Python] `src/runtime/shaders/*.ts` をビルド時 Python 生成（`.wgsl` / バンドル）と Pyodide ロード時 Python 生成に分類 — 未着手
    - [ ] T969.1.2 [終盤][Python] 標準カーネル群（`matvec`・`attention`・`fused`・`prompt`・`sample` 等）の WGSL 生成器を Python 化し `shaders.js` を大幅削減 — 未着手
    - [ ] T969.1.3 [終盤][Python] 拡張カーネル群（`moe`・`mxfp4`・`sparse-attn`・`vit`・`superblocks`・`stateful` 等）の WGSL 生成器を Python 化し `naga`・Dawn CI 一致を確認 — 未着手
  - [ ] T969.2 [終盤][Python][GPU] `src/runtime/gpu/` のロード時静的メタ・ルーティング表（541 行）の Python 自動生成化 — 未着手
    - [ ] T969.2.1 [終盤][Python] `weights-route.ts`・`packings.ts`・`kinds.ts`・`activations.ts` を `scripts/gen_schema.py` で Python 正本から自動生成 — 未着手
    - [ ] T969.2.2 [終盤][Python] `gpu/requests.ts`・`timing.ts` の非ホットパスを整理し `gpu/` を純粋な WebGPU コマンド実行層へ集約 — 未着手
    - [ ] T969.2.3 [終盤][テスト] `tests/gpu/`・`plan-keys-check.ts` で自動生成表の整合を検証 — 未着手
  - [ ] T969.3 [終盤][Python][ベンチマーク] `src/runtime/benchmark/gpu/` の CPU リファレンス検算群（1,364 行）の Python 集約 — 未着手
    - [ ] T969.3.1 [終盤][評価] `check.ts`・`layercheck.ts`・`generatecheck.ts`・`gpu/reference.ts`・`halves.ts` と `src/python/engine/` の重複を整理 — 未着手
    - [ ] T969.3.2 [終盤][Python] 非ホットパスの CPU リファレンス検算を Python 正本へ集約し TS 側は GPU 実行結果の受け渡しのみへ簡素化 — 未着手
    - [ ] T969.3.3 [終盤][テスト] `tests/bench/`・`tests/gpu-check/` を Python 検算正本へ整合化 — 未着手
- [ ] T970 [終盤][Python][ビルド・スキーマ・カタログ] `scripts/` ツール 7 本（1,442 行）・契約スキーマ（1,340 行）・`src/models/`（1,572 行）・`benchmark/tables/`（2,098 行）の Python 統一 — 未着手
  - [ ] T970.1 [終盤][Python][ビルド] `scripts/` の非ホットパス TS ツール 7 本（1,442 行）の Python 統一 — 未着手
    - [ ] T970.1.1 [終盤][Python] WGSL ツール 2 本（`build_wgsl.ts`・`validate_wgsl.ts`）を `scripts/build_wgsl.py`・`scripts/validate_wgsl.py` へ移行 — 未着手
    - [ ] T970.1.2 [終盤][Python] カタログツール 5 本（`build_catalog_split.ts`・`verify_catalog.ts`・`check_hf_links.ts`・`update_catalog_entry.ts`・`export_catalog.ts`）を Python へ移行 — 未着手
    - [ ] T970.1.3 [終盤][CI] `package.json`・`Makefile`・`.github/workflows/` の呼び出し先を Python スクリプトへ切替え旧 `.ts` を削除 — 未着手
  - [ ] T970.2 [終盤][Python][スキーマ] `src/runtime/contracts/`（1,121 行）・`schemas.ts`（219 行）の Python 単一正本自動生成化 — 未着手
    - [ ] T970.2.1 [終盤][Python] `scripts/gen_schema.py` を拡張し `contracts/form.ts`・`plan.ts`・`conduct.ts`・`messages.ts`・`gpu/protocol.ts` を Python 正本から自動生成 — 未着手
    - [ ] T970.2.2 [終盤][Python] `src/runtime/schemas.ts`（Valibot）を Python スキーマ正本から自動生成し手書き二重管理を解消 — 未着手
    - [ ] T970.2.3 [終盤][CI] `scripts/gen_schema.py --check` で全契約型・スキーマのドリフト 0 を CI 常時保証 — 未着手
  - [ ] T970.3 [終盤][Python][カタログ] `src/models/`（1,572 行）と `src/benchmark/tables/`（2,098 行）の Python 移行 — 未着手
    - [ ] T970.3.1 [終盤][Python] `src/models/` のカタログ・メタデータ・メモリ計算生成を Python ビルド時生成へ移行しブラウザ側は静的 JSON 読込＋薄い型定義へ縮小 — 未着手
    - [ ] T970.3.2 [終盤][評価] `src/benchmark/tables/`（22 ファイル 2,098 行）の Pyodide Python 側移行に伴う `/benchmark/` 起動コストとメリットを検証し採否を確定 — 未着手
    - [ ] T970.3.3 [終盤][Python] 採択範囲の移行と `tests/bench/`・`models-check.ts`・`picker-meta-check.ts` の整合化 — 未着手
- [ ] T971 [終盤][Python][テスト・整理] 静的検査（`checks/`・`contracts/`）・シェルスクリプト 41 本・`page/` 非 DOM・モノレポ骨格の Python 統一と整理 — 未着手
  - [ ] T971.1 [終盤][Python][テスト] `tests/checks/`（2,846 行）・`tests/contracts/`（10,757 行）の静的検査の `pytest` 統合 — 未着手
    - [ ] T971.1.1 [終盤][テスト] `tests/checks/` のファイル・YAML・ドキュメント・台帳検査（`workflows-check`・`docs-check`・`dist-check` 等）を `pytest` へ移行 — 未着手
    - [ ] T971.1.2 [終盤][テスト] `tests/contracts/` の非ブラウザ・非 JS 固有の契約検査（`task-ledger-check`・`catalog-check`・`models-check`・`hf-links-check` 等）を `pytest` へ移行 — 未着手
    - [ ] T971.1.3 [終盤][CI] `package.json` の `contracts` と `tests.yml` を Python 静的検査＋最小 TS/ブラウザ検査構成へ整理 — 未着手
  - [ ] T971.2 [終盤][Python][整理] `src/page/` 非 DOM ロジック（約 814 行）と `tests/**/*.sh` ハーネス（41 本 3,086 行）の Python 統一 — 未着手
    - [ ] T971.2.1 [終盤][評価] `src/page/` の非 DOM 純粋ロジック（`repository.ts`・`translating.ts`・`lines.ts`・`parameters.ts`・`address.ts`・`fields.ts`・`thought.ts`・`recovery.ts`・`remaining.ts`）の Python 移行範囲を判定 — 未着手
    - [ ] T971.2.2 [終盤][Python] `tests/browser/*.sh`・`page/*.sh`・`reference/*.sh`・`scripts/*.sh`・`suite/*.sh`（41 本）を Python（`pytest` / `tests/lib/`）へ段階統合 — 未着手
    - [ ] T971.2.3 [終盤][CI] `.github/workflows/`・`Makefile` から旧シェルスクリプト呼び出しを整理し Python ランナーへ統一 — 未着手
  - [ ] T971.3 [終盤][整理][構成] `apps/`・`packages/` モノレポ骨格と実験プロトタイプ（`webnn.ts` 等）の整理 — 未着手
    - [ ] T971.3.1 [終盤][監査] `apps/web/`・`packages/{contracts,kernels,models,runtime,python}/` の実参照有無を調査し不要 TS スタブを整理 — 未着手
    - [ ] T971.3.2 [終盤][整理] `src/runtime/webnn.ts`（72 行）等の未使用実験プロトタイプの存廃・配置を整理し `webnn-check.ts` と整合化 — 未着手
    - [ ] T971.3.3 [終盤][ドキュメント] `README.md`・`docs/architecture.md` のディレクトリ構成図を整理後の Python 中心構成へ更新 — 未着手
- [ ] T972 [終盤][Python][ベンチマーク] ベンチマーク実行計画・セクション制御・結果集計（`src/runtime/benchmark/` 非 GPU 実行部約 4,032 行・`src/benchmark/` 979 行）の Python 正本化 — 未着手
  - [ ] T972.1 [終盤][Python] `src/runtime/benchmark/` のセクション計画・端末能力分類・結果集計の Python 化 — 未着手
    - [ ] T972.1.1 [終盤][Python] `sections.ts`・`device.ts`・`layerparts.ts`・`nextgen.ts` から計画生成・端末属性分類を `src/python/benchmark/` へ移行 — 未着手
    - [ ] T972.1.2 [終盤][Python] 計測結果集計・速度比算出・合否判定ロジックを `src/python/benchmark/` へ集約 — 未着手
    - [ ] T972.1.3 [終盤][整理] TS 側 `src/runtime/benchmark/` を WASM/WebGPU 純粋計測ループと生時間（ms）返却のみへ縮退 — 未着手
  - [ ] T972.2 [終盤][Python] `src/benchmark/` ページ制御・実行オプション解析の Python 集約 — 未着手
    - [ ] T972.2.1 [終盤][Python] `run.ts`・`section.ts`・`model.ts`・`page-memory.ts` の URL パラメータ解釈・実行スケジュールを Python へ移行 — 未着手
    - [ ] T972.2.2 [終盤][Python] メモリ集計と進捗状態計算を Python 正本へ移行 — 未着手
    - [ ] T972.2.3 [終盤][テスト] `/benchmark/?run=quick`・`standard`・`full` の出力 JSON 一致と E2E 通過を検証 — 未着手
- [ ] T973 [終盤][Python][ストレージ] OPFS/Cache メタ管理・配置戦略・ソース解決・エラー分類（`src/runtime/kept/` 666 行・`worker/sources.ts` 342 行・`failure.ts` 等）の Python 正本化 — 未着手
  - [ ] T973.1 [終盤][Python] OPFS / CacheStorage メタデータ・配置・失効判定の Python 化 — 未着手
    - [ ] T973.1.1 [終盤][Python] OPFS マニフェスト索引・キャッシュ鍵・容量配分ロジックを `src/python/engine/storage_plan.py` へ集約 — 未着手
    - [ ] T973.1.2 [終盤][Python] バージョン失効・GC 候補選定ロジックを Python 正本へ集約 — 未着手
    - [ ] T973.1.3 [終盤][整理] `src/runtime/kept/*.ts` を OPFS / CacheStorage ブラウザハンドル I/O のみの薄いグルーへ縮小 — 未着手
  - [ ] T973.2 [終盤][Python] ソース URL 解決・エラー分類（`worker/sources.ts`・`failure.ts`・`updated.ts`）の Python 化 — 未着手
    - [ ] T973.2.1 [終盤][Python] `worker/sources.ts` の HF リポジトリ解決・ファイルリスト生成を Python 正本へ移行 — 未着手
    - [ ] T973.2.2 [終盤][Python] `failure.ts`・`updated.ts` の HTTP エラー／OOM 原因分類メッセージを Python 正本へ移行 — 未着手
    - [ ] T973.2.3 [終盤][テスト] `kept-check`・`updated-check`・`sources` 契約テストを Python 構成へ整合化 — 未着手
- [ ] T974 [終盤][Python][テスト] ベンチマーク・評価テストハーネス（`tests/bench/` 36 本 5,368 行・`tests/eval/` TS/SH 183 行）の `pytest` 統一 — 未着手
  - [ ] T974.1 [終盤][Python] `tests/bench/`（36 本 5,368 行）の段階的 `pytest` 移行 — 未着手
    - [ ] T974.1.1 [終盤][Python] `tests/bench/` のテーブル整形・デバイス計画・`gpuplan` 検証系を `pytest` へ移行 — 未着手
    - [ ] T974.1.2 [終盤][Python] カーネル計測ラッパ（`saluki-kernel-bench`・`ternary-bench`・`sample-bench` 等）の集計・判定を Python へ移行 — 未着手
    - [ ] T974.1.3 [終盤][整理] 移行済み TS ベンチテストを削除し `pytest` での全件通過を確認 — 未着手
  - [ ] T974.2 [終盤][Python] `tests/eval/` 残余 TS/SH の Python 一本化 — 未着手
    - [ ] T974.2.1 [終盤][Python] `perplexity.ts`・`document_measure.ts` を Python 評価モジュールへ統合 — 未着手
    - [ ] T974.2.2 [終盤][Python] `wllama_native.sh`・`wllama_flags.sh` を Python ラッパへ置換 — 未着手
    - [ ] T974.2.3 [終盤][CI] 移行完了した旧 TS/SH を削除し `Makefile`・CI ワークフローを `pytest` 呼び出しへ切替 — 未着手
- [ ] T975 [終盤][Python][E2E] ブラウザ E2E・GPU 検算ハーネス・共通テストライブラリ（`tests/browser/`・`tests/page/`・`tests/gpu-check/`・`tests/lib/` 計 66 本 9,497 行）の Python 移行 — 未着手
  - [ ] T975.1 [終盤][Python] `tests/lib/`（27 本 1,971 行）と `tests/gpu-check/`（11 本 2,517 行）の Python 統一 — 未着手
    - [ ] T975.1.1 [終盤][Python] `tests/lib/` の静的サーバ・スクリーンショット・待機・進行監視ヘルパを `tests/lib/*.py` へ統合 — 未着手
    - [ ] T975.1.2 [終盤][Python] `tests/gpu-check/` の参照モデル・合否判定（`reference.ts`・`verdicts.ts`・`models.ts`）を Python へ移行 — 未着手
    - [ ] T975.1.3 [終盤][テスト] 移行した Python ヘルパ・検算ロジックの単体テスト通過と重複 TS 削除を確認 — 未着手
  - [ ] T975.2 [終盤][Python] `tests/browser/`（17 本 2,902 行）と `tests/page/`（11 本 2,107 行）の Playwright Python 化 — 未着手
    - [ ] T975.2.1 [終盤][Python] `tests/browser/`（`e2e.ts`・`updated-in-browser.ts` 等 17 本）を `pytest` + Playwright Python へ段階移行 — 未着手
    - [ ] T975.2.2 [終盤][Python] `tests/page/`（`page-27b*.ts` 等 11 本）を Playwright Python へ移行 — 未着手
    - [ ] T975.2.3 [終盤][CI] ブラウザ E2E ワークフローを Python ランナーへ切替え旧 TS/SH テストを削除 — 未着手
- [ ] T976 [終盤][Python][テスト] ランタイム・GPU・Worker・Fakes テスト群（`tests/runtime/`・`tests/gpu/`・`tests/worker/`・`tests/fakes/`・`tests/unchanged/` 等 116 本約 22,746 行）の `pytest` 移行 — 未着手
  - [ ] T976.1 [終盤][Python] `tests/fakes/`（1,094 行）・`tests/runtime/`（7,257 行）・`tests/worker/`（4,005 行）・`tests/worker-sink/`（925 行）の `pytest` 化 — 未着手
    - [ ] T976.1.1 [終盤][Python] `tests/fakes/`（`gpu-answers`・`gpu-model`・`gpu-plans`・`webgpu`）のフェイク定義を Python フィクスチャへ移行 — 未着手
    - [ ] T976.1.2 [終盤][Python] `tests/runtime/`・`tests/worker/`・`tests/worker-sink/` のうち Python 化済みロジック検証を `pytest` へ移行 — 未着手
    - [ ] T976.1.3 [終盤][整理] 移行完了した重複 TS テストを削除し `pytest` 全通過を確認 — 未着手
  - [ ] T976.2 [終盤][Python] `tests/gpu/`（5,094 行）・`tests/gpu-part/`・`tests/gpu-worker-parts/`・`tests/gpu-default/`・`tests/unchanged/`・`tests/page-parts/`（計 4,371 行）の整理と `pytest` 化 — 未着手
    - [ ] T976.2.1 [終盤][Python] 適合判定・選択・トークン計画（`tests/gpu/`・`gpu-part/`・`gpu-default/`）を `pytest` へ移行 — 未着手
    - [ ] T976.2.2 [終盤][Python] 回帰不変（`tests/unchanged/`）・ページ部分試験（`tests/page-parts/`）を `pytest` へ移行 — 未着手
    - [ ] T976.2.3 [終盤][テスト] WebGPU コマンドエンコード直結の最小 TS テストのみ残し、テスト実行時間と重複を削減 — 未着手
- [ ] T977 [終盤][Python][テスト] スモーク・カーネル参照検証・ツリー検査（`tests/smoke/`・`tests/kernels/`・`tests/kernels-browser/`・`tests/tree.ts` 計 33 本約 7,951 行）の Python 参照正本化 — 未着手
  - [ ] T977.1 [終盤][Python] `tests/tree.ts`・`tests/types.ts`・`tests/smoke/` の Python 統一 — 未着手
    - [ ] T977.1.1 [終盤][Python] `tests/tree.ts` を `tests/tree.py` へ一本化し重複ツリー検査コードを削除 — 未着手
    - [ ] T977.1.2 [終盤][Python] `tests/smoke/`（`core.ts`・`options.ts`・`kernels.ts` 1,433 行）の期待値・シナリオ検証を Python スモークテストへ移行 — 未着手
    - [ ] T977.1.3 [終盤][テスト] 移行後のスモーク・ツリー検査が CI で完全再現することを確認 — 未着手
  - [ ] T977.2 [終盤][Python] `tests/kernels/`（5,194 行）・`tests/kernels-browser/`（1,003 行）の参照計算 Python 正本化 — 未着手
    - [ ] T977.2.1 [終盤][Python] `ternary-forms.ts`・`nextgen-gpu-check.ts` 等の参照数学・テストベクタ生成を Python（NumPy）へ集約 — 未着手
    - [ ] T977.2.2 [終盤][整理] WASM バイナリ実行のみ薄いランナーへ分離し重複 TS 参照計算を削除 — 未着手
    - [ ] T977.2.3 [終盤][テスト] 数値照合とレポートを `pytest` で完結させ全カーネル通過を確認 — 未着手
- [ ] T978 [終盤][Python][UI] UI 状態・ピッカー検索フィルタ・ストリーム状態還元・Markdown 前処理（`src/page/` 残余非描画ロジック約 1,426 行）の Python 正本化 — 未着手
  - [ ] T978.1 [終盤][Python] モデルピッカー検索・フィルタ・互換スコア計算の Python 化 — 未着手
    - [ ] T978.1.1 [終盤][Python] 237 モデルの検索・絞り込み・ソート・互換判定ロジックを `src/python/ui/picker.py` へ移行 — 未着手
    - [ ] T978.1.2 [終盤][整理] `ModelPicker.tsx`・`ModelPickerFilters.tsx`・`choose.ts`・`list.ts` を Python 計算結果の描画のみへ簡素化 — 未着手
    - [ ] T978.1.3 [終盤][テスト] フィルタ条件組合せ・検索速度・ピッカー UI 契約テストの通過を確認 — 未着手
  - [ ] T978.2 [終盤][Python] ストリームイベント還元・Markdown/数式前処理の Python 化 — 未着手
    - [ ] T978.2.1 [終盤][Python] `receiver.ts`・`remembered.ts` のストリームメッセージ状態還元を Python へ移行 — 未着手
    - [ ] T978.2.2 [終盤][Python] `markdown.ts`・`markdown-enhance.ts` のコードブロック／数式前処理を Python へ移行 — 未着手
    - [ ] T978.2.3 [終盤][テスト] `pytest` で状態遷移・Markdown 前処理・XSS 境界の単体テストを網羅 — 未着手
- [ ] T979 [終盤][Python][WebGPU] `src/runtime/gpu/` ロード時バッファ配置・Vision パッチ計画・アダプタ能力判定（非実行部約 1,410 行）の Python 計画正本化 — 未着手
  - [ ] T979.1 [終盤][Python] GPU 重みバッファレイアウトとアダプタ能力判定の Python 化 — 未着手
    - [ ] T979.1.1 [終盤][Python] `gpu/weights.ts` のバッファ分割・256B アラインメント・オフセット表生成を Python へ移行 — 未着手
    - [ ] T979.1.2 [終盤][Python] `gpu/device.ts` のアダプタ能力・上限分類ロジックを Python へ移行 — 未着手
    - [ ] T979.1.3 [終盤][整理] TS 側 `gpu/weights.ts`・`gpu/device.ts` を Python 計画表に従う `createBuffer` / `writeBuffer` 実行のみへ縮退 — 未着手
  - [ ] T979.2 [終盤][Python] `gpu/vision.ts` の Vision パッチ計画・タイル配置計算の Python 化 — 未着手
    - [ ] T979.2.1 [終盤][Python] `gpu/vision.ts` の画像グリッド分割・パッチ位置埋め込み計画を `src/python/engine/mmproj.py` へ集約 — 未着手
    - [ ] T979.2.2 [終盤][整理] TS 側 `gpu/vision.ts` を計画表に基づくテクスチャ／バッファ転送とシェーダ起動のみへ簡素化 — 未着手
    - [ ] T979.2.3 [終盤][テスト] Dawn CI および `pytest` で GPU 計画表と出力ロジットの完全一致を確認 — 未着手
- [ ] T980 [終盤][Python][ビルド] ビルド前処理・資産マニフェスト・タスクランナー（`vite.config.ts` 170 行内生成部・`Makefile`・`package.json`）の Python 統合オーケストレータ化 — 未着手
  - [ ] T980.1 [終盤][Python] `vite.config.ts` 前処理ロジックの Python 抽出 — 未着手
    - [ ] T980.1.1 [終盤][Python] `python_archive`・カタログ分割・WGSL バンドル・資産マニフェスト生成を `scripts/build_assets.py` へ統合 — 未着手
    - [ ] T980.1.2 [終盤][整理] `vite.config.ts` から `./src/models.ts`・`./src/page/folder.ts` 直接参照を排し Python 生成マニフェスト読込へ切替 — 未着手
    - [ ] T980.1.3 [終盤][テスト] 開発サーバのファイル監視リビルドと本番ビルド生成物の完全一致を確認 — 未着手
  - [ ] T980.2 [終盤][Python][CI] 開発・検証タスクランナーの Python 統一 — 未着手
    - [ ] T980.2.1 [終盤][Python] `codegen`・`lint`・`types`・`contracts`・`build` を一括／部分実行できる Python CLI（`scripts/dev.py`）を整備 — 未着手
    - [ ] T980.2.2 [終盤][整理] `Makefile`・`package.json` スクリプトを `scripts/dev.py` 呼び出しへ簡素化 — 未着手
    - [ ] T980.2.3 [終盤][テスト] `npm run build`・`dist-check`・全 CI ワークフローでの再現性を検証 — 未着手
- [ ] T981 [終盤][Python][Worker] ダウンロードジョブ計画・Range 分割・Worker ロード状態機械・計測集計（`jobs.ts` 525 行・`worker/` 残余 8 本約 900 行）の Python 正本化 — 未着手
  - [ ] T981.1 [終盤][Python] `src/runtime/jobs.ts`（525 行）・`worker/ranges.ts`（198 行）のダウンロード計画 Python 化 — 未着手
    - [ ] T981.1.1 [終盤][Python] `jobs.ts`・`ranges.ts` の Range チャンク分割・並列度決定・リトライバックオフを `src/python/engine/download_plan.py` へ移行 — 未着手
    - [ ] T981.1.2 [終盤][整理] TS 側 `jobs.ts`・`ranges.ts` を `fetch` 実行とストリーム転送のみの薄いランナーへ縮小 — 未着手
    - [ ] T981.1.3 [終盤][テスト] 途中中断・Range 再試行・並列進捗集計の `pytest` 単体テストを追加 — 未着手
  - [ ] T981.2 [終盤][Python] Worker ロード状態機械・計測・鮮度判定（`load.ts`・`timing.ts`・`translate.ts`・`request.ts`・`loaded.ts`・`head.ts`・`outdated.ts`）の Python 化 — 未着手
    - [ ] T981.2.1 [終盤][Python] `load.ts`・`loaded.ts`・`request.ts`・`translate.ts` のモデルロード状態機械を Python 正本へ集約 — 未着手
    - [ ] T981.2.2 [終盤][Python] `head.ts`・`outdated.ts` のキャッシュ鮮度判定と `timing.ts` の区間計測集計を Python 正本へ集約 — 未着手
    - [ ] T981.2.3 [終盤][テスト] `worker-check`・`worker-memory-check` を Python 状態機械正本構成へ整合化 — 未着手
- [ ] T982 [終盤][Python][WebGPU] WebGPU パイプライン形態選定・バインド構成記述・起動グラフ組立（`gpu/{forms,tokenforms,start,block-cache,extensions}.ts` 計 1,117 行）の Python 計画正本化 — 未着手
  - [ ] T982.1 [終盤][Python] `gpu/forms.ts`・`tokenforms.ts`・`extensions.ts` のパイプライン選定 Python 化 — 未着手
    - [ ] T982.1.1 [終盤][Python] 層種別・量子化形式・拡張機能に応じた WebGPU パイプライン形態・ワークグループ寸法選定を Python 計画器へ移行 — 未着手
    - [ ] T982.1.2 [終盤][整理] TS 側 `forms.ts`・`tokenforms.ts`・`extensions.ts` を Python 記述表からの `createComputePipelineAsync` 発行のみへ縮退 — 未着手
    - [ ] T982.1.3 [終盤][テスト] 全 25 モデル家族×量子化形式でのパイプライン選定一致を `pytest` で検証 — 未着手
  - [ ] T982.2 [終盤][Python] `gpu/start.ts`・`block-cache.ts` の起動計画とキャッシュ鍵管理の Python 化 — 未着手
    - [ ] T982.2.1 [終盤][Python] `gpu/start.ts`・`block-cache.ts` の初期化順序・ブロックキャッシュ鍵設計を Python 正本へ集約 — 未着手
    - [ ] T982.2.2 [終盤][整理] TS 側の重複起動判定ロジックを削除し薄い初期化ランナーへ縮退 — 未着手
    - [ ] T982.2.3 [終盤][テスト] Dawn CI・`tests/gpu/` でパイプライン選定結果と推論出力の一致を検証 — 未着手
- [ ] T983 [終盤][Python][ランタイム] `src/runtime/forward/` 残余セットアップ・KV/ステージング計画・型定義（`forward/{alone,cache,gpusidehelpers,engine-types,staging,control}.ts` 計 877 行）の Python 正本化 — 未着手
  - [ ] T983.1 [終盤][Python] KV/ステージング配置計算と制御ビット定義の Python 化 — 未着手
    - [ ] T983.1.1 [終盤][Python] `cache.ts`・`staging.ts`・`control.ts` のバッファオフセット・制御フラグ定義を `src/python/engine/plan.py` へ統合 — 未着手
    - [ ] T983.1.2 [終盤][Python] `engine-types.ts` を `scripts/gen_schema.py` による Python 正本からの自動生成へ移行 — 未着手
    - [ ] T983.1.3 [終盤][テスト] 生成型定義の `--check` 検証とオフセット整合 `pytest` を追加 — 未着手
  - [ ] T983.2 [終盤][Python] `alone.ts`・`gpusidehelpers.ts` のロード時計画分離 — 未着手
    - [ ] T983.2.1 [終盤][Python] `alone.ts`・`gpusidehelpers.ts` の GPU 単独配置初期化パラメータ計算を Python 計画器へ移行 — 未着手
    - [ ] T983.2.2 [終盤][整理] TS 側 `alone.ts`・`gpusidehelpers.ts` を実行ループ呼び出しのみへ簡素化 — 未着手
    - [ ] T983.2.3 [終盤][テスト] `tests/gpu-part/`・`tests/runtime/` で初期化計画と推論結果の一致を検証 — 未着手
- [ ] T984 [終盤][Python][WASM] `kernels/` メタ定義生成（`blocks/types.ts` 378 行の Python 自動生成化）と `wasm64` 変換の `kernels/build.py` 集約検証 — 未着手
  - [ ] T984.1 [終盤][Python] `kernels/blocks/types.ts` の `schema/packings.json` Python 自動生成化 — 未着手
    - [ ] T984.1.1 [終盤][Python] `scripts/gen_schema.py` を拡張しスーパーブロック／IQ の定数・オフセット定義を `schema/packings.json` から自動生成 — 未着手
    - [ ] T984.1.2 [終盤][整理] 手書き `kernels/blocks/types.ts` を自動生成出力へ切替えドリフト防止チェックを追加 — 未着手
    - [ ] T984.1.3 [終盤][テスト] 自動生成前後でコンパイル済み `.wasm` のバイナリ一致・全カーネルテスト通過を確認 — 未着手
  - [ ] T984.2 [終盤][Python] `kernels/wasm64.ts` 後段パッチの `kernels/build.py` 集約可否検証 — 未着手
    - [ ] T984.2.1 [終盤][評価] `afterCompile` の 64-bit メモリ宣言書換を `kernels/build.py` 内の純 Python WASM セクション書換へ寄せられるか検証 — 未着手
    - [ ] T984.2.2 [終盤][Python] 可能な 64-bit メモリ宣言書換を `kernels/build.py` へ統合 — 未着手
    - [ ] T984.2.3 [終盤][テスト] `wasm64` 回帰テスト（`T947`）で変換前後バイナリと実行結果の一致を確認 — 未着手
- [ ] T985 [終盤][Python][UI] `src/page/` 末尾非 DOM 設定・モデル解決・入力整形ヘルパ（8 本計 600 行）の Python 正本化 — 未着手
  - [ ] T985.1 [終盤][Python] 設定既定値・モデル解決・プロンプト整形ルールの Python 集約 — 未着手
    - [ ] T985.1.1 [終盤][Python] `settings.ts`・`model.ts`・`target.ts`・`choosing.ts`・`folder.ts` の解決・検証ルールを `src/python/ui/config.py` へ移行 — 未着手
    - [ ] T985.1.2 [終盤][Python] `composer.ts`・`answer.ts` のプロンプト整形・応答整形ルールを Python 正本へ移行 — 未着手
    - [ ] T985.1.3 [終盤][Python] `shiki-langs.ts` の言語エイリアス定義を Python 正本へ移行 — 未着手
  - [ ] T985.2 [終盤][テスト] 最小 DOM 接着化と `pytest`・UI 回帰検証 — 未着手
    - [ ] T985.2.1 [終盤][整理] 上記 8 ファイルを DOM イベント配線のみの極薄グルーへ整理 — 未着手
    - [ ] T985.2.2 [終盤][テスト] `pytest` で設定既定値・モデル解決・プロンプト整形の境界テストを追加 — 未着手
    - [ ] T985.2.3 [終盤][テスト] ブラウザ E2E で設定復元・モデル切替・コードハイライトの回帰ゼロを確認 — 未着手
- [ ] T986 [終盤][Python][依存整理] Python 正本化に伴う不要 npm 依存撤去（`@huggingface/jinja`・`fflate`・`valibot`・旧 TS テスト依存）とバンドル軽量化 — 未着手
  - [ ] T986.1 [終盤][Python] ランタイム npm 依存（`@huggingface/jinja`・`fflate`・`valibot`）の撤去 — 未着手
    - [ ] T986.1.1 [終盤][整理] `T966`・`T968`・`T970` 完了後に `@huggingface/jinja`・`fflate` を `package.json` から削除し Python 正本（`template.py`・`zipfile`）へ完全切替 — 未着手
    - [ ] T986.1.2 [終盤][整理] `valibot` を `package.json` から削除し Python スキーマ検証へ完全切替 — 未着手
    - [ ] T986.1.3 [終盤][計測] 撤去前後の `dist/` バンドルサイズ削減量と初回ロード時間を計測・記録 — 未着手
  - [ ] T986.2 [終盤][整理] 開発用 npm 依存（`@babel/parser`・`amaro`・`selenium-webdriver`・`vitest` 等）の棚卸しと削減 — 未着手
    - [ ] T986.2.1 [終盤][整理] `T974`〜`T977` 完了後に不要となった `@babel/parser`・`amaro`・`selenium-webdriver`・`vitest` を `devDependencies` から削除 — 未着手
    - [ ] T986.2.2 [終盤][整理] `package-lock.json` を再生成し `npm audit` 警告とインストール所要時間削減を確認 — 未着手
    - [ ] T986.2.3 [終盤][テスト] 依存削減後の `npm ci`・`npm run build`・全 `pytest`・CI 通過を確認 — 未着手
- [ ] T987 [終盤][Python][CI] `.github/workflows/` 14 本（2,029 行）内のインライン Bash / Node スクリプトの Python CI ヘルパ（`scripts/ci/`）抽出・統一 — 未着手
  - [ ] T987.1 [終盤][Python] ワークフロー内インラインロジックの `scripts/ci/` 抽出 — 未着手
    - [ ] T987.1.1 [終盤][Python] プレビュー配信・アーティファクト比較・サマリ生成のインラインスクリプトを `scripts/ci/` Python モジュールへ抽出 — 未着手
    - [ ] T987.1.2 [終盤][Python] 環境準備・対象選定・キャッシュ判定ロジックを `scripts/ci/` へ統一 — 未着手
    - [ ] T987.1.3 [終盤][CI] `.github/workflows/*.yml`（14 本）を宣言的な `python3 scripts/ci/...` 呼び出し中心へ簡素化 — 未着手
  - [ ] T987.2 [終盤][テスト] CI ヘルパのローカル単体テスト化 — 未着手
    - [ ] T987.2.1 [終盤][テスト] `scripts/ci/` の主要分岐（失敗判定・サマリ整形・対象選定）を `pytest` でローカル検証可能にする — 未着手
    - [ ] T987.2.2 [終盤][テスト] `workflows-check` で全 14 ワークフローの構文・呼び出し先実在を検証 — 未着手
    - [ ] T987.2.3 [終盤][CI] PR・手動起動で全ワークフローの実行回帰ゼロを確認 — 未着手
- [ ] T988 [終盤][Python][ランタイム] `forward/engine.ts`（573 行）・`gpuside.ts`（554 行）のロード時スクラッチ配置・重み表構築を Python 計画へ分離しホットループのみへ純化 — 未着手
  - [ ] T988.1 [終盤][Python] スクラッチ配置・層別オフセット表の Python 計画器抽出 — 未着手
    - [ ] T988.1.1 [終盤][Python] `createForward` 内のロード時スクラッチオフセット・層別重みテーブル計算を `src/python/engine/plan.py` へ移行 — 未着手
    - [ ] T988.1.2 [終盤][Python] `gpuside.ts` のロード時ハイブリッド配置テーブル計算を Python 計画器へ移行 — 未着手
    - [ ] T988.1.3 [終盤][整理] `engine.ts`・`gpuside.ts` を Python が渡すフラットなオフセット表を読むだけの純粋な 1 トークン実行ホットループへ縮退 — 未着手
  - [ ] T988.2 [終盤][ベンチマーク] 推論速度非劣化と数値一致の検証 — 未着手
    - [ ] T988.2.1 [終盤][テスト] 全モデル家族（Llama・Qwen3.5・Gemma 3/4・MoE・3 値・MXFP4）で分離前後のビット／許容誤差一致を確認 — 未着手
    - [ ] T988.2.2 [終盤][ベンチマーク] CPU・WebGPU の decode tok/s および prefill ms/tok に劣化がないことを計測確認 — 未着手
    - [ ] T988.2.3 [終盤][テスト] `tests/runtime/`・`tests/gpu/` 全契約テスト通過を確認 — 未着手
- [ ] T989 [終盤][Python][ランタイム] `gpu/block.ts` 初期化計画・`forward/threads.ts` スレッド分割計画の Python 分離と TS 設定ファイル整理 — 未着手
  - [ ] T989.1 [終盤][Python] `gpu/block.ts`・`forward/threads.ts` の計画ロジック Python 分離 — 未着手
    - [ ] T989.1.1 [終盤][Python] `gpu/block.ts` のブロック容量算出（`roomFor`）とバインド記述生成を Python 計画器へ移行 — 未着手
    - [ ] T989.1.2 [終盤][Python] `forward/threads.ts` のスレッド数・行チャンク分割計画・`shortWords` 文言を Python 計画器へ移行 — 未着手
    - [ ] T989.1.3 [終盤][整理] TS 側 `block.ts`・`threads.ts` をコマンド発行と `Atomics` 同期実行のみへ純化し、`tests/runtime/`・Dawn CI で一致を確認 — 未着手
  - [ ] T989.2 [終盤][整理] Python 化完了後の TS 設定ファイル最小化 — 未着手
    - [ ] T989.2.1 [終盤][整理] `T974`〜`T986` 完了後に不要となった `tsconfig.tests.json`・`vitest.config.ts`・`bunfig.toml` を撤去 — 未着手
    - [ ] T989.2.2 [終盤][整理] 残存 TS（ホットパス＋最小ブラウザ接着）用の最小 `tsconfig` へ集約 — 未着手
    - [ ] T989.2.3 [終盤][テスト] `npm run types`・`npm run lint`・`npm run build`・全 `pytest` の通過を確認 — 未着手
- [ ] T990 [終盤][Python][推論] サンプリング処理（`kernels/kernel/sample.ts` 337 行の重複除去）の `engine/sampler.py` 単一正本化 — 未着手
  - [ ] T990.1 [終盤][Python] `engine/sampler.py` への全バックエンド共通サンプリング統合 — 未着手
    - [ ] T990.1.1 [終盤][Python] CPU・WebGPU 共通でロジット（または Top-K 候補）を `engine/sampler.py` へ渡す統一インターフェースを実装 — 未着手
    - [ ] T990.1.2 [終盤][Python] `DRY`・`presence`・`frequency`・`logit_bias`・文法制約（`T916`）・Mirostat（`T959`）の全バックエンド一元実行を結線 — 未着手
    - [ ] T990.1.3 [終盤][整理] `kernels/kernel/sample.ts` から重複サンプリング関数を撤去し高速 `argmax` / Top-K 抽出のみへ縮小 — 未着手
  - [ ] T990.2 [終盤][ベンチマーク] 1 トークンあたりオーバーヘッド計測と決定論的一致検証 — 未着手
    - [ ] T990.2.1 [終盤][ベンチマーク] 語彙 32k / 128k / 256k での Python サンプラ呼出オーバーヘッド（ms/tok）を計測し 1% 未満を確認 — 未着手
    - [ ] T990.2.2 [終盤][テスト] 固定シードでの CPU・WebGPU・Python 単体の出力トークン完全一致を `pytest` で検証 — 未着手
    - [ ] T990.2.3 [終盤][テスト] WASM バイナリサイズ削減量と `tests/kernels/` 全通過を確認 — 未着手
- [ ] T991 [終盤][Python][評価] `forward/{engineloop,attention,ffn,linear,convolution}.ts`（1,048 行）の Python 層駆動（`modelforward.py`）移行可否ベンチと段階統合 — 未着手
  - [ ] T991.1 [終盤][評価] Python 外側ループ駆動（`ctypes.CDLL` / WebGPU バッチ送信）のオーバーヘッド実測 — 未着手
    - [ ] T991.1.1 [終盤][ベンチマーク] 1 層ごとの Python→WASM（`ctypes.CDLL`）呼出コストと現行 TS `engineloop.ts` の tok/s 差を PC・iPhone・Android で計測 — 未着手
    - [ ] T991.1.2 [終盤][ベンチマーク] 1 層／バッチ単位の Python→WebGPU 駆動オーバーヘッドを実測比較 — 未着手
    - [ ] T991.1.3 [終盤][設計] 実測に基づき「Python 駆動へ統合する層制御」と「TS ホットループに据え置く層制御」の最終境界を確定 — 未着手
  - [ ] T991.2 [終盤][Python] 許容範囲内の層ディスパッチ統合と重複 TS 削減 — 未着手
    - [ ] T991.2.1 [終盤][Python] 速度劣化が許容範囲の非マルチスレッド／状態層／拡張層ディスパッチを `modelforward.py` 正本へ統合 — 未着手
    - [ ] T991.2.2 [終盤][整理] 統合済み重複層制御を `forward/{engineloop,attention,ffn,linear,convolution}.ts` から削減 — 未着手
    - [ ] T991.2.3 [終盤][テスト] 統合後の全モデル家族参照一致と `/benchmark/` 実測回帰ゼロを検証 — 未着手
- [ ] T992 [終盤][Python][WebGPU] WebGPU 層別コマンド発行ロジック（`gpu/` 8 本計 1,609 行）の Python ディスパッチテープ生成＋極薄 TS リプレイ層化 — 未着手
  - [ ] T992.1 [終盤][Python] Python ディスパッチテープ生成器（`src/python/gpu/dispatch_plan.py`）の実装 — 未着手
    - [ ] T992.1.1 [終盤][Python] Decode（1 トークン）・Prefill（ブロック）の層別ディスパッチ命令列生成を `src/python/gpu/dispatch_plan.py` に実装 — 未着手
    - [ ] T992.1.2 [終盤][Python] Attention・MoE・Convolution・MXFP4 拡張層と uniform 更新オフセットのテープ生成を実装 — 未着手
    - [ ] T992.1.3 [終盤][WebGPU] 生成されたフラット命令列を `GPUComputePassEncoder` へ流し込む極薄 TS リプレイ層（約 80 行）を実装 — 未着手
  - [ ] T992.2 [終盤][テスト][性能] 既存 8 ファイルの縮退と速度・数値完全一致検証 — 未着手
    - [ ] T992.2.1 [終盤][整理] `gpu/{tokens,tokenrun,attention,tokenattention,linear,moe,convolution,mxfp4}.ts` の分岐・組立コードを撤去しリプレイ層へ統合 — 未着手
    - [ ] T992.2.2 [終盤][テスト] Dawn CI で全モデル家族の出力ロジット完全一致を検証 — 未着手
    - [ ] T992.2.3 [終盤][ベンチマーク] iPhone Safari・Android 実機で decode / prefill 速度非劣化を確認 — 未着手
- [ ] T993 [終盤][Python][Worker] `src/runtime/worker.ts`（288 行）のメッセージルータ・`loadOf`/`generate` 制御の Python RPC コントローラ集約 — 未着手
  - [ ] T993.1 [終盤][Python] Python Worker RPC コントローラ（`src/python/engine/worker_rpc.py`）の実装 — 未着手
    - [ ] T993.1.1 [終盤][Python] `init`・`load`・`generate`・`translate`・`cancel` の状態遷移を `src/python/engine/worker_rpc.py` へ集約 — 未着手
    - [ ] T993.1.2 [終盤][Python] 進捗イベント・エラー通知・キャンセル競合制御を Python RPC 層へ統一 — 未着手
    - [ ] T993.1.3 [終盤][整理] `src/runtime/worker.ts` を約 40 行の `onmessage` → Python 委譲と `postMessage` 転送のみの極薄グルーへ縮小 — 未着手
  - [ ] T993.2 [終盤][テスト] Worker RPC 契約と中断・エラー復帰の検証 — 未着手
    - [ ] T993.2.1 [終盤][テスト] `pytest` で全メッセージ種別・途中中断・例外通知の単体テストを網羅 — 未着手
    - [ ] T993.2.2 [終盤][テスト] 連続モデル切替・同時リクエスト拒否の境界テストを追加 — 未着手
    - [ ] T993.2.3 [終盤][テスト] ブラウザ E2E でチャット生成・翻訳・モデル切替・キャンセルの回帰ゼロを確認 — 未着手
- [ ] T994 [終盤][Python][配信] `scripts/python_archive.py` の機能別アーカイブ遅延分割（`core` / `converter` / `gpu` / `benchmark` / `ui`）と Pyodide オンデマンド展開 — 未着手
  - [ ] T994.1 [終盤][Python] 機能別再現可能アーカイブ分割とサイズ予算管理 — 未着手
    - [ ] T994.1.1 [終盤][Python] `scripts/python_archive.py` を拡張し `core`・`converter`・`gpu`・`benchmark`・`ui` の決定論的 ZIP 分割生成を実装 — 未着手
    - [ ] T994.1.2 [終盤][Python] 各アーカイブのファイルサイズ上限予算チェックと差分レポートを追加 — 未着手
    - [ ] T994.1.3 [終盤][Worker] `worker/pyodide.ts` に必要機能の初回利用時のみ対応 ZIP を取得・`unpackArchive` する遅延ローダを追加 — 未着手
  - [ ] T994.2 [終盤][テスト] アーカイブ網羅・重複禁止・起動時間回帰検証 — 未着手
    - [ ] T994.2.1 [終盤][テスト] `src/python/` の全 `.py` がちょうど 1 つのアーカイブに収まり漏れ・重複がないことを検証する `pytest` 契約を追加 — 未着手
    - [ ] T994.2.2 [終盤][テスト] 遅延アーカイブ未取得→初回アクセス展開→2 回目キャッシュ再利用の E2E テストを追加 — 未着手
    - [ ] T994.2.3 [終盤][ベンチマーク] チャット初回起動時の Python 展開サイズと起動時間（ms）が分割前より短縮されることを実測確認 — 未着手
- [ ] T995 [終盤][Python][信頼性] Pyodide JS↔Python FFI 境界のゼロコピー転送・`PyProxy` リーク自動検知とライフサイクル統一 — 未着手
  - [ ] T995.1 [終盤][Python] ゼロコピー `memoryview` / `TypedArray` 橋渡しと `PyProxy` 自動解放ラッパ — 未着手
    - [ ] T995.1.1 [終盤][ランタイム] `toJs({ create_proxies: false })`・`create_pyproxies` 抑制・`try/finally` 自動 `destroy()` を強制する共通 FFI ヘルパを整備 — 未着手
    - [ ] T995.1.2 [終盤][Python] 大容量テンソル・ロジット・ディスパッチテープの受け渡しをコピー無し `memoryview` / `Uint32Array` ビューへ統一 — 未着手
    - [ ] T995.1.3 [終盤][テスト] ゼロコピー転送のバッファ非複製と例外発生時の確実な `destroy()` を単体テストで検証 — 未着手
  - [ ] T995.2 [終盤][テスト] `PyProxy` リーク自動検知テストの導入 — 未着手
    - [ ] T995.2.1 [終盤][テスト] 長時間生成・モデル切替・ベンチマーク反復後に未解放 `PyProxy` 数が 0 であることを検証する回帰テストを追加 — 未着手
    - [ ] T995.2.2 [終盤][実機] iPhone Safari 模擬メモリ負荷下で FFI 経由ヒープ増加が定数範囲内に収まることを確認 — 未着手
    - [ ] T995.2.3 [終盤][CI] FFI 境界の `PyProxy` リーク・メモリ増加回帰を CI で常時チェック — 未着手
- [ ] T996 [終盤][Python][起動] `src/python/` 遅延 import 最適化・循環依存禁止ゲート・`python_facts.py` 生成物最小化（Pyodide コールドスタート予算化） — 未着手
  - [ ] T996.1 [終盤][Python] 遅延 import 最適化と循環依存・起動時間ゲート — 未着手
    - [ ] T996.1.1 [終盤][Python] `src/python/` 全体の import グラフを解析し、`core` 初期化時に変換・ベンチ・GPU 計画・マルチモーダル系が即時ロードされないよう遅延 import 化 — 未着手
    - [ ] T996.1.2 [終盤][テスト] 循環 import 禁止を静的検証する `pytest` ゲートを追加 — 未着手
    - [ ] T996.1.3 [終盤][テスト] 初回 `import llm` 所要時間上限（`python3 -X importtime` 計測）を検証する回帰テストを追加 — 未着手
  - [ ] T996.2 [終盤][整理] `scripts/python_facts.py`（`src/runtime/built/facts/`）の最小化 — 未着手
    - [ ] T996.2.1 [終盤][整理] `T968`〜`T970` 完了後に不要となった `src/runtime/built/facts/` 事前生成 TS モジュールを棚卸し — 未着手
    - [ ] T996.2.2 [終盤][整理] `scripts/python_facts.py` の出力を Pyodide 起動前ブートストラップに必要な最小集合のみへ縮退 — 未着手
    - [ ] T996.2.3 [終盤][テスト] 最小化後の `make python`・`npm run build`・ブラウザ初回起動の回帰ゼロを確認 — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消・Python 優先方針の徹底）」→「高（実機安定化・WebGPU 性能）」→「中（推論基盤・軽量化・CI）」→「低（型安全・UX・整理）」の順で進める。

### T907 [高][実機][ベンチマーク] iPhone Safari 実機保護（`maxBufferSize` / Jetsam OOM ガード）と 2026-12-10 実測記録アーカイブ — 状態: **未着手**
- 背景: `T876` 実機計測で iPhone Safari の `max buffer 683 MiB`・タブメモリ上限（2〜3 GB）により `GPU: full breakdown`（19 段階・`Llama 3.2 1B` 約 1.24 GB）が強制リロードされることが判明した。

#### T907.1 [高][ベンチマーク] `gpuPlan`・`src/benchmark/gpu.ts` への `maxBufferSize`・モバイルメモリ上限ガード追加 — 状態: **未着手**
##### T907.1.1 [高][ベンチマーク] `gpuPlan()` で `adapter.maxBufferSize` と `deviceMemory` 不明（Safari）時に `Llama 3.2 1B` フル確保ステップを自動除外・スキップ理由記録 — 状態: **未着手**
##### T907.1.2 [中][UI] `benchmark/index.html` の `GPU: full breakdown` 周辺にモバイルメモリ警告と `Run quick` 推奨表示を追加 — 状態: **未着手**
##### T907.1.3 [中][テスト] `tests/bench/gpuplan.ts` に低 `maxBufferSize`（683 MiB）条件でのステップ除外テストを追加 — 状態: **未着手**

#### T907.2 [中][記録] 2026-12-10 iPhone Safari 実測レポートのアーカイブ — 状態: **未着手**
##### T907.2.1 [中][記録] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` に `Run quick`（`9edd852`）全計測表と環境メタデータを保存 — 状態: **未着手**
##### T907.2.2 [低][記録] `2026-12-03-iphone-safari.md` との比較差分（`matmul_t2` 修正・`Next-gen kernels` 実測値）を追記 — 状態: **未着手**
##### T907.2.3 [低][記録] `T551`・`T566`・`T578`・`T579.2` の見送り確定根拠と `docs/notes/owner-devices.md` の最新化を反映 — 状態: **未着手**

### T908 [高][WebGPU][性能] iPhone Safari 実測に基づく `Sparse Attention`（0.10×）・`ViT`（0.50×）の CPU/GPU 自動ルーティングとシェーダ最適化 — 状態: **未着手**
- 背景: `T876` 実機計測で `MXFP4`（1.71×）・`Ergo Sparse MoE`（1.30×）は GPU 優位だが、`Sparse Attention`（0.10×）と `ViT patch + attn`（0.50×）は Apple GPU で CPU より低速だった。

#### T908.1 [高][WebGPU] 方針 9 準拠の `Sparse Attention`・`ViT` 実測ベース CPU/GPU 自動ルーティング — 状態: **未着手**
##### T908.1.1 [高][WebGPU] `Sparse Attention` で小規模コンテキスト長・選択ブロック数時に CPU 経路を自動選択する閾値判定を実装 — 状態: **未着手**
##### T908.1.2 [高][WebGPU] `src/runtime/worker/vision.ts` でパッチ数・実測速度に基づき `ViT` を CPU/GPU 自動振り分け — 状態: **未着手**
##### T908.1.3 [中][テスト] `worker-vision-webgpu-check.ts`・`extensions-dispatch-check.ts` に閾値ルーティング検証を追加 — 状態: **未着手**

#### T908.2 [中][WebGPU] `ViT`・`Sparse Attention` のマルチステップ dispatch 統合とバッファ再利用 — 状態: **未着手**
##### T908.2.1 [中][WebGPU] `src/runtime/gpu/vit.ts` のパッチ埋め込み・LayerNorm・双方向 Attention の単一 submit 化とバッファ再利用 — 状態: **未着手**
##### T908.2.2 [中][WebGPU] `Sparse Attention` ブロックインデクサ＋選択 Flash Attention の 1 エンコーダ統合を実装 — 状態: **未着手**
##### T908.2.3 [中][ベンチマーク] `benchmark/nextgen.ts` で統合前後の速度比を再計測し改善を確認 — 状態: **未着手**

### T909 [高][メモリ][推論] KV キャッシュ Q8_0 量子化による長文メモリ半減（iPhone Safari・低 RAM 端末向け） — 状態: **未着手**
- 背景: 現行の KV キャッシュは FP16 固定。iPhone Safari（`max buffer 683 MiB`・タブ上限 2〜3 GB）で長文コンテキストを安全に伸ばすため Q8_0 KV 量子化を導入する。

#### T909.1 [高][Python] Python 正本での Q8_0 KV キャッシュ設計と品質検証 — 状態: **未着手**
##### T909.1.1 [高][Python] `src/python/engine/` にブロックサイズ 32 の Q8_0 KV 量子化・逆量子化リファレンス関数を実装 — 状態: **未着手**
##### T909.1.2 [高][テスト] 合成ランダム KV・長文コンテキスト（4,096 tok）での量子化誤差とメモリ半減を `pytest` で検証 — 状態: **未着手**
##### T909.1.3 [高][評価] 主要モデル（Llama 3.2・Qwen3・Gemma 3）で FP16 KV 対 Q8_0 KV の perplexity 差分とメモリ削減量を実測 — 状態: **未着手**

#### T909.2 [中][カーネル][WebGPU] WASM SIMD・WebGPU Attention の Q8_0 KV 対応と自動切替 — 状態: **未着手**
##### T909.2.1 [中][CPU] `kernels/` の `flash_attn` へ Q8_0 KV 読み書き経路を実装 — 状態: **未着手**
##### T909.2.2 [中][テスト] `pytest`・カーネル試験で CPU Q8_0 KV の FP16 対比数値一致を検証 — 状態: **未着手**
##### T909.2.3 [中][WebGPU] WebGPU Attention シェーダの Q8_0 KV 対応と低メモリ端末／長文コンテキストでの自動有効化 — 状態: **未着手**

### T910 [高][性能][Python] マルチターン Prefix KV キャッシュ再利用とシステムプロンプト KV の OPFS 永続化 — 状態: **未着手**
- 背景: 複数ターンの会話や固定システムプロンプト・翻訳プロンプトで先頭共通トークンを毎回再 prefill しないことで、特に iPhone の初回応答時間（TTFT）を大幅に短縮する。

#### T910.1 [高][Python] 共通プレフィックス一致判定と KV 位置巻き戻し再利用 — 状態: **未着手**
##### T910.1.1 [高][Python] `src/python/engine/model.py`・`generation.py` に前回トークン列との最長共通プレフィックス検出を実装 — 状態: **未着手**
##### T910.1.2 [高][Python] KV 位置巻き戻しと非巻き戻し層（Stateful / Delta Rule / Sliding Window）の安全フォールバック判定を実装 — 状態: **未着手**
##### T910.1.3 [高][テスト] マルチターン会話・編集再送信時の出力一致（フル prefill 対 Prefix 再利用）と TTFT 短縮を `pytest` で検証 — 状態: **未着手**

#### T910.2 [中][OPFS] 固定システムプロンプト／翻訳テンプレート KV の OPFS 保存・復元 — 状態: **未着手**
##### T910.2.1 [中][Python] KV スナップショットのシリアライズ形式（モデル版・トークナイザハッシュ・プレフィックスハッシュ付き）を Python で定義 — 状態: **未着手**
##### T910.2.2 [中][Worker] OPFS への KV スナップショット保存・読み込み・モデル更新時自動無効化を実装 — 状態: **未着手**
##### T910.2.3 [中][テスト] OPFS KV スナップショットの保存→復元→生成一致およびモデル更新時の失効を E2E で検証 — 状態: **未着手**

### T911 [中][WebGPU][推論] WebGPU 全位置ロジット一括出力（`forward_many_logits`）の実装と Speculative Decoding（`T880`）再評価基盤 — 状態: **未着手**
- 背景: `T880` 見送りの主因だったバッチ全位置ロジット未対応を解消し、一括検証・perplexity 計測・Speculative Decoding 再評価の土台を整える。

#### T911.1 [中][WebGPU] `gpu/block.ts`・`forward.ts` への `forward_many_logits` 実装と Dawn CI 検証 — 状態: **未着手**
##### T911.1.1 [中][WebGPU] `src/runtime/gpu/block.ts` で全位置 hidden state に対する一括 classifier 投影・ロジット読み戻し経路を実装 — 状態: **未着手**
##### T911.1.2 [中][ランタイム] `src/runtime/forward.ts` へ `forwardManyLogits()` API を実装 — 状態: **未着手**
##### T911.1.3 [中][テスト] WebGPU 一括ロジット出力と CPU フォールバックの全位置数値一致テストを追加 — 状態: **未着手**
##### T911.1.4 [中][CI] `gpu-prompt.yml`（Dawn）へ `forward_many_logits` 数値一致検証を編入 — 状態: **未着手**

#### T911.2 [低][推論] `forward_many_logits` 上での Speculative Decoding（`k=4` 一括検証）実測評価 — 状態: **未着手**
##### T911.2.1 [低][推論] `engine/speculative.py` を `forwardManyLogits()` へ接続する `k=4` ドラフト一括検証プロトタイプを実装 — 状態: **未着手**
##### T911.2.2 [低][ベンチマーク] 受理率 α 別（0.5 / 0.7 / 0.85）およびドラフト／ターゲット組別の実効 tok/s とメモリ増分を実測 — 状態: **未着手**
##### T911.2.3 [低][運用] 実測結果に基づき `T880` のブラウザ統合採否を再判定し台帳・`docs/tasks/wont-do.md` へ反映 — 状態: **未着手**

### T912 [中][UI][性能] 初期バンドル軽量化（`gpu.js` 392 kB・`wake.js` 345 kB・`shaders.js` 279 kB・`katex.js` 259 kB の遅延分割） — 状態: **未着手**
- 背景: `T890` の `shiki-langs` 分割後も `gpu.js`・`wake.js`・`shaders.js`・`katex.js` が大きくモバイル初回起動とメモリ使用量を圧迫している。

#### T912.1 [中][UI] `katex`・`wake.js` のオンデマンド動的インポート化 — 状態: **未着手**
##### T912.1.1 [中][UI] 数式デリミタ（`$...$` / `$$...$$`）検出時のみ `katex`（259 kB＋フォント群）を動的読み込みするよう Markdown 描画を改修 — 状態: **未着手**
##### T912.1.2 [中][分析] `wake.js`（345 kB）のモジュール依存グラフとサイズ内訳を可視化し分離対象を特定 — 状態: **未着手**
##### T912.1.3 [中][UI] `wake.js` の初期表示不要モジュールを動的インポートへ分離 — 状態: **未着手**

#### T912.2 [中][Worker] `gpu.js`・`shaders.js` の標準量子化チャンクと新世代拡張チャンクの動的分割 — 状態: **未着手**
##### T912.2.1 [中][Worker] `shaders.js`（279 kB）から MXFP4・ViT・MoE・3 値専用シェーダをモデル別動的チャンクへ分離 — 状態: **未着手**
##### T912.2.2 [中][Worker] `gpu.js`（392 kB）の拡張カーネル群（Vision・MoE・MXFP4・Sparse）をモデル特性に応じた遅延ロードへ変更 — 状態: **未着手**
##### T912.2.3 [中][Worker] 動的チャンク取得失敗時の安全エラー表示・CPU フォールバック動作を確認 — 状態: **未着手**

#### T912.3 [中][テスト] バンドルサイズ予算・`dist-check.ts` ルール 12・初回起動回帰検証 — 状態: **未着手**
##### T912.3.1 [中][テスト] `dist-check.ts` ルール 12 の通過と分割前後（`gpu.js`・`wake.js`・`shaders.js`・`katex.js`）のサイズ削減量を計測 — 状態: **未着手**
##### T912.3.2 [中][テスト] 動的チャンク読込（数式表示・拡張モデル切替）の Playwright E2E を追加 — 状態: **未着手**
##### T912.3.3 [中][ベンチマーク] モバイル模擬回線（Slow 4G）での初回描画・対話可能時間（TTI）短縮を計測 — 状態: **未着手**

### T913 [中][CI][WGSL] `naga-cli` の `enable subgroups;` 対応追従と `validate_wgsl.ts` スキップ分岐の撤廃 — 状態: **未着手**
- 背景: `T898.1.2`（`71a10dba`）で `naga-cli 31.0.1` 未対応の `enable subgroups;` を一時スキップしている。

#### T913.1 [中][CI] 上流 `wgpu` / `naga-cli` の `subgroups` 対応版更新 — 状態: **未着手**
##### T913.1.1 [中][調査] 上流 `wgpu` / `naga-cli` の `enable subgroups;` 安定対応版とビルド要件を確認 — 状態: **未着手**
##### T913.1.2 [中][CI] `.github/workflows/tests.yml` とローカル開発ガイドの `naga-cli` バージョンを更新 — 状態: **未着手**
##### T913.1.3 [中][テスト] `naga-cli` 単体で `enable subgroups;` を含む全生成シェーダの構文・型検証通過を確認 — 状態: **未着手**

#### T913.2 [中][WGSL] `validate_wgsl` スキップ分岐撤廃と全シェーダ検証化 — 状態: **未着手**
##### T913.2.1 [中][WGSL] `validate_wgsl` から `subgroups` スキップ分岐を撤去し全 351 生成シェーダ＋18 `.wgsl` を検証対象化 — 状態: **未着手**
##### T913.2.2 [中][テスト] 意図的な不正 `subgroups` 構文が `validate_wgsl` で確実に失敗する負例テストを追加 — 状態: **未着手**
##### T913.2.3 [中][CI] CI（`tests.yml`）で全 WGSL 検証エラー 0 件の通過を確認 — 状態: **未着手**

### T914 [中][UX][オフライン] 完全オフライン動作（PWA・Service Worker アプリシェル／Pyodide ランタイムキャッシュ） — 状態: **未着手**
- 背景: 変換済みモデルは OPFS に保存されるが、アプリ本体や Pyodide ランタイムはオンライン前提のまま。機内モードでもキャッシュ済みモデルをそのまま推論できるようにする。

#### T914.1 [中][オフライン] Web App Manifest と `public/coi.js` によるアプリシェル・WASM・Pyodide キャッシュ — 状態: **未着手**
##### T914.1.1 [中][オフライン] `manifest.webmanifest`（アイコン・テーマ色・スタンドアロン設定）を追加し `index.html` から参照 — 状態: **未着手**
##### T914.1.2 [中][オフライン] `public/coi.js` にアプリシェル（HTML・JS・CSS・WASM）事前キャッシュと COI ヘッダ両立ロジックを実装 — 状態: **未着手**
##### T914.1.3 [中][オフライン] Pyodide ランタイム（WASM・stdlib・wheel）の Cache API 永続キャッシュと新デプロイ時の旧キャッシュ自動パージを実装 — 状態: **未着手**
##### T914.1.4 [中][テスト] `tests/contracts/coi-js-check.ts` へオフラインキャッシュ・更新パージ契約テストを追加 — 状態: **未着手**

#### T914.2 [低][UX] オフライン状態検知とキャッシュ済みモデル自動フィルタ — 状態: **未着手**
##### T914.2.1 [低][UX] `navigator.onLine` 変化検知バナーとオフライン起動ガイドを UI へ実装 — 状態: **未着手**
##### T914.2.2 [低][UX] オフライン時に OPFS 保存済みモデルのみ自動絞り込み表示するフィルタ連動を実装 — 状態: **未着手**
##### T914.2.3 [低][テスト] Playwright `context.setOffline(true)` でのキャッシュ済みモデル起動・推論 E2E を追加 — 状態: **未着手**

### T915 [中][UX][永続化] 会話履歴のローカル永続化（リロード復元・マルチスレッド）と Python シリアライズ書き出し — 状態: **未着手**
- 背景: iPhone Safari のタブ再読み込み等で会話履歴が消えてしまうため、ブラウザローカル完結の永続化とエクスポート機能を整備する。

#### T915.1 [中][UX] ローカル会話履歴の永続化とスレッド切替 — 状態: **未着手**
##### T915.1.1 [中][UX] IndexedDB / OPFS による会話スレッド永続化スキーマと自動保存ロジックを実装 — 状態: **未着手**
##### T915.1.2 [中][UX] ページリロード時のアクティブスレッド自動復元と新規作成・タイトル変更・削除操作を実装 — 状態: **未着手**
##### T915.1.3 [低][UI] サイドバー／モバイルドロワーによるスレッド一覧切替と検索を実装 — 状態: **未着手**

#### T915.2 [低][Python] 会話履歴の Markdown / JSON エクスポート・インポート — 状態: **未着手**
##### T915.2.1 [低][Python] Python 側での会話履歴 Markdown / JSON シリアライズ・デシリアライズ（版管理付き）を実装 — 状態: **未着手**
##### T915.2.2 [低][UI] チャット画面へ JSON/Markdown エクスポート・インポートボタンを追加 — 状態: **未着手**
##### T915.2.3 [低][テスト] 永続化・書き出し・読み込みラウンドトリップと破損ファイル拒否の `pytest`・E2E を追加 — 状態: **未着手**

### T916 [中][推論][Python] JSON Schema / 文法制約付きサンプリングの Python 正本実装と `/decide/` 強化 — 状態: **未着手**
- 背景: `/decide/` の構造化判定はプロンプト指示のみに依存しており出力崩れが起こりうる。Python 側ロジットマスクで 100% 妥当な JSON 出力を保証する。

#### T916.1 [中][Python] Python 文法ベースロジットマスク（`src/python/engine/grammar.py`）の実装 — 状態: **未着手**
##### T916.1.1 [中][Python] 軽量 JSON / JSON Schema 状態機械と許可トークンマスク生成を `src/python/engine/grammar.py` に実装 — 状態: **未着手**
##### T916.1.2 [中][Python] `src/python/engine/sampler.py` へロジットマスクフックを結線 — 状態: **未着手**
##### T916.1.3 [中][ベンチマーク] 1 トークンあたりのマスク生成オーバーヘッド（ms/tok）を計測・検証 — 状態: **未着手**

#### T916.2 [中][UI] `/decide/` への構造化出力強制モード統合と検証 — 状態: **未着手**
##### T916.2.1 [中][Python] `src/python/engine/decide.py` へ JSON Schema 制約付きサンプリングモードを結線 — 状態: **未着手**
##### T916.2.2 [中][UI] `/decide/` ページへスキーマ強制トグルと制約違反ゼロ表示を追加 — 状態: **未着手**
##### T916.2.3 [中][テスト] `pytest` でネスト・配列・enum を含む複雑 JSON Schema の 100% パース成功を自動検証 — 状態: **未着手**

### T917 [中][Python][エコシステム] `pyodide-llm` Python パッケージ公開 API（Pure Python Wheel・JupyterLite / Pyodide 3 行利用） — 状態: **未着手**
- 背景: プロジェクト名通り Pyodide 上の Python ライブラリとして再利用しやすくし、デモページ以外（JupyterLite・独立 HTML・ローカル Python）からも統一 API で呼べるようにする。

#### T917.1 [中][Python] 公開 Python API ファサードと `pyproject.toml` パッケージ化 — 状態: **未着手**
##### T917.1.1 [中][Python] `pyodide_llm` 公開 API のコア操作（`load()`・`generate()`・ストリーミングイテレータ）を実装 — 状態: **未着手**
##### T917.1.2 [中][Python] 翻訳・判定 API（`translate()`・`decide()`）と型スタブ（`py.typed`）を整備 — 状態: **未着手**
##### T917.1.3 [中][ビルド] `pyproject.toml` で Pure Python Wheel（`.whl`）をビルド可能にし、メタデータ・収録ファイル・依存関係を検証 — 状態: **未着手**

#### T917.2 [低][ドキュメント] JupyterLite / 汎用 Pyodide からの利用検証と導入ガイド — 状態: **未着手**
##### T917.2.1 [低][テスト] 独立した Pyodide 環境で `micropip` / `.whl` 読み込み→モデル推論の最小 E2E 動作を確認 — 状態: **未着手**
##### T917.2.2 [低][テスト] ローカル CPython 環境での `.whl` インストール→推論・翻訳 `pytest` 検証を追加 — 状態: **未着手**
##### T917.2.3 [低][ドキュメント] `README.md`・`docs/` に Python API リファレンスと JupyterLite 3 行クイックスタートを追記 — 状態: **未着手**

### T918 [中][CI][運用] 14 GitHub Actions ワークフローの実行時間・キャッシュ最適化とパイプライン簡素化 — 状態: **未着手**
- 背景: `Deploy to GitHub Pages` が約 5 分かかるなど 14 ワークフロー全体の所要時間と重複実行が大きい。キャッシュ効率化と Python 統合後の構成整理で回転速度を上げる。

#### T918.1 [中][CI] ビルド・`naga`・WASM・Pyodide キャッシュ効率化とパスフィルタ最適化 — 状態: **未着手**
##### T918.1.1 [中][CI] `deploy.yml`・`tests.yml`・`browsers.yml` の工程別所要時間を計測しボトルネック一覧を作成 — 状態: **未着手**
##### T918.1.2 [中][CI] `naga-cli`・WASM カーネル・npm・pip キャッシュ鍵と並列ジョブ分割を最適化 — 状態: **未着手**
##### T918.1.3 [中][CI] ドキュメント／台帳のみ変更時の不要ビルド・不要テストを安全にスキップするパスフィルタを整備 — 状態: **未着手**

#### T918.2 [低][CI] `T967`〜`T971` 進行に連動した重複 TS 契約ジョブの `pytest` 集約 — 状態: **未着手**
##### T918.2.1 [低][CI] Python へ移行完了した静的検査を `pytest` 単一ジョブへ統合し Node 起動コストを削減 — 状態: **未着手**
##### T918.2.2 [低][CI] 全ワークフローのジョブ実行時間を `GITHUB_STEP_SUMMARY` へ統一出力 — 状態: **未着手**
##### T918.2.3 [低][テスト] 最適化前後でテスト網羅の欠落がないことを `workflows-check` で検証 — 状態: **未着手**

### T919 [低][型安全][整理] TypeScript 非 null アサーション（`!` 141→80 以下）と型キャスト（118→60 以下）の第 3 段階削減 — 状態: **未着手**
- 背景: `T891` で `SURE_MOST=141`・`CAST_MOST=118` まで削減済み。残存箇所を領域別に削減し型安全性をさらに高める。

#### T919.1 [低][型安全] `src/benchmark/`・`src/page/` の非 null アサーションとキャスト削減 — 状態: **未着手**
##### T919.1.1 [低][型安全] `src/benchmark/` の DOM 要素取得・テーブル整形の `!` と `as` を型ガードへ置換 — 状態: **未着手**
##### T919.1.2 [低][型安全] `src/page/` のコンポーネント・イベント処理の `!` と `as` を型ガードへ置換 — 状態: **未着手**
##### T919.1.3 [低][テスト] `src/benchmark/`・`src/page/` 削減後の `npm run types`・UI 契約テスト通過を確認 — 状態: **未着手**

#### T919.2 [低][型安全] `src/runtime/` の削減と `tests/types.ts` 上限引き下げ — 状態: **未着手**
##### T919.2.1 [低][型安全] `src/runtime/gpu/`・`src/runtime/forward/` 境界の残存 `!` と `as` を整理 — 状態: **未着手**
##### T919.2.2 [低][型安全] `src/runtime/worker/`・`src/runtime/kept/` の残存 `!` と `as` を整理 — 状態: **未着手**
##### T919.2.3 [低][CI] `tests/types.ts` の `SURE_MOST`（≤80）・`CAST_MOST`（≤60）を引き下げ `npm run types` 通過を確認 — 状態: **未着手**

### T920 [低][カタログ][UX] 大型・3 値モデルのメモリ警告閾値統一（`T691` 残課題）と `maxBufferSize` 連動互換ガイド — 状態: **未着手**
- 背景: `T691` で保留だった 4 GB / 8 GB / 16 GB 警告文面の食い違いを整理し、iPhone Safari の `max buffer 683 MiB` 等と連動した端末適合表示を整備する。

#### T920.1 [低][カタログ] 4 GB / 8 GB / 16 GB 警告閾値と文面の統一（`T691` 残課題解消） — 状態: **未着手**
##### T920.1.1 [低][設計] Ternary Bonsai 4B（4 GB 端末）・Saluki 27B（8 GB 端末）・約 8,000 MB 対 16 GB 表記の統一閾値仕様を確定 — 状態: **未着手**
##### T920.1.2 [低][カタログ] `src/models/memory.ts` と `catalog/models.json` のメモリ警告文面を新閾値へ反映 — 状態: **未着手**
##### T920.1.3 [低][テスト] `tests/contracts/models-check.ts` を新閾値に合わせて更新し全 237 モデルの整合を検証 — 状態: **未着手**

#### T920.2 [低][UI] WebGPU `maxBufferSize`・モバイル上限に連動した `ModelPicker` 互換バッジ表示 — 状態: **未着手**
##### T920.2.1 [低][UI] 端末メモリおよび `adapter.limits.maxBufferSize` とモデル要件を照合する適合判定ロジックを実装 — 状態: **未着手**
##### T920.2.2 [低][UI] `ModelPicker.tsx` に超過モデルの事前注意バッジと軽量代替モデル案内リンクを表示 — 状態: **未着手**
##### T920.2.3 [低][テスト] `tests/contracts/picker-ui-check.ts` へ低 `maxBufferSize`（683 MiB）時のバッジ表示契約テストを追加 — 状態: **未着手**

### T921 [低][CI][ベンチマーク] `Run quick`（`?run=quick`・`T900`）の `bench-check.ts` ブラウザ E2E 編入 — 状態: **未着手**
- 背景: `T900` で追加した軽量・モバイル安全モードの回帰を防止するため CI で自動検証する。

#### T921.1 [低][テスト] `tests/bench/bench-check.ts` への `?run=quick` 実行検証追加 — 状態: **未着手**
##### T921.1.1 [低][テスト] `tests/bench/bench-check.ts` に `?run=quick` 実行フラグと 4 セクション（`device`・`cpu`・`gpu`・`nextgen`）完走アサーションを追加 — 状態: **未着手**
##### T921.1.2 [低][テスト] 5 段階 GPU 計画（`quick` モード）および重い 19 段階ステップ除外の検証を追加 — 状態: **未着手**
##### T921.1.3 [低][テスト] `?run=quick` 終了後の Markdown・JSON エクスポート構造と必須キー整合を検証 — 状態: **未着手**

#### T921.2 [低][CI] CI ワークフロー編入とモバイル軽量モード回帰監視 — 状態: **未着手**
##### T921.2.1 [低][CI] `.github/workflows/bench.yml` へ `?run=quick` E2E 検証ジョブを編入 — 状態: **未着手**
##### T921.2.2 [低][CI] `?run=quick` 完走時間・メモリ上限の閾値アラートを CI へ追加 — 状態: **未着手**
##### T921.2.3 [低][ドキュメント] `docs/notes/dev-setup.md`・`docs/agents/verification.md` に `?run=quick` 検証手順を追記 — 状態: **未着手**

### T922 [低][マルチモーダル][UX] マルチモーダル添付 UX 拡充（貼付・複数画像・パッチ予算表示・モバイル軽量リサイズ） — 状態: **未着手**
- 背景: `T887` で画像・動画フレーム入力は動作するが、クリップボード貼付・複数画像・パッチ消費トークン可視化・iPhone 高解像度写真の軽量リサイズを整備して実用性を高める。

#### T922.1 [低][UI] 画像添付導線とパッチトークン予算表示の強化 — 状態: **未着手**
##### T922.1.1 [低][UI] `src/page/image.ts` へクリップボード貼付（Ctrl+V）とドラッグ＆ドロップ取込を実装 — 状態: **未着手**
##### T922.1.2 [低][UI] 複数画像のサムネイル一覧・個別削除・並び替えプレビュー UI を実装 — 状態: **未着手**
##### T922.1.3 [低][Python] Python 側 `mmproj.py` のパッチ計算と連動した想定消費トークン数・メモリ目安表示を実装 — 状態: **未着手**

#### T922.2 [低][実機] モバイル高解像度画像の自動軽量リサイズと E2E 検証 — 状態: **未着手**
##### T922.2.1 [低][実機] iPhone 写真ライブラリ由来の高解像度画像（EXIF 回転補正含む）をモデル上限解像度へ事前縮小 — 状態: **未着手**
##### T922.2.2 [低][実機] 非対応ファイル形式・サイズ超過時の安全エラーメッセージと添付クリアを実装 — 状態: **未着手**
##### T922.2.3 [低][テスト] `tests/browser/` に複数画像貼付・自動リサイズ・キャンセルの E2E テストを追加 — 状態: **未着手**

### T923 [低][品質][評価] Python 正本による量子化フォーマット横断の自動品質回帰ベンチ（Q8_0 / Q4_K / MXFP4 / 3 値 / 1-bit） — 状態: **未着手**
- 背景: 量子化方式・カーネル・シェーダ変更時に品質劣化を見落とさないよう、日本語・英語・コード・翻訳の小規模評価セットを Python で一元実行できる回帰ベンチを整備する。

#### T923.1 [低][Python] 多言語・タスク横断ミニ評価セットと Perplexity / 出力一致ランナー — 状態: **未着手**
##### T923.1.1 [低][Python] `tests/eval/` に日本語・英語・コード・翻訳の固定ミニ評価データセットを整備 — 状態: **未着手**
##### T923.1.2 [低][Python] 量子化形式横断で Perplexity・厳密一致率・BLEU/chrF を算出する Python 評価ランナーを実装 — 状態: **未着手**
##### T923.1.3 [低][評価] Q8_0・Q4_K・MXFP4・3 値・1-bit 各形式のベースライン値を計測し JSON 記録 — 状態: **未着手**

#### T923.2 [低][CI] 品質劣化閾値チェックと回帰レポート自動生成 — 状態: **未着手**
##### T923.2.1 [低][Python] ベースライン比の Perplexity 悪化閾値判定ロジックを実装 — 状態: **未着手**
##### T923.2.2 [低][Python] フォーマット横断の Markdown 比較表自動生成を実装 — 状態: **未着手**
##### T923.2.3 [低][CI] 量子化・カーネル変更 PR および手動起動ワークフローで回帰レポートを出力 — 状態: **未着手**

### T924 [中][セキュリティ][Python] 外部モデル入力（`?hf=`・GGUF・safetensors・Jinja テンプレート・Markdown 出力）の防御強化と Python 境界ファズテスト — 状態: **未着手**
- 背景: 任意の `?hf=` リポジトリやローカル GGUF・Jinja テンプレート・LLM 生成 Markdown をブラウザ内で処理するため、異常入力による DoS（メモリ枯渇・無限ループ）や XSS を体系的に防ぐ。

#### T924.1 [中][Python] 外部チェックポイント／テンプレートパーサの上限ガードと `pytest` ファズテスト — 状態: **未着手**
##### T924.1.1 [中][Python] `gguf.py`・`readers.py` に異常ヘッダ長・巨大テンソル次元・負オフセットの境界ガードを追加 — 状態: **未着手**
##### T924.1.2 [中][Python] `template.py`・`tokenizer.py` に過深ネスト・ループステップ上限・破損 UTF-8・語彙上限ガードを追加 — 状態: **未着手**
##### T924.1.3 [中][テスト] `tests/unit/` に破損 GGUF・悪意あるメタデータ・異常 Jinja テンプレートの境界ファズ `pytest` を追加 — 状態: **未着手**

#### T924.2 [中][UI][セキュリティ] CSP 厳格化と生成 Markdown 出力サニタイズ検証 — 状態: **未着手**
##### T924.2.1 [中][UI] `index.html`・`benchmark/index.html`・`decide/index.html` の CSP を整理し不要な権限・インラインスクリプトを排除 — 状態: **未着手**
##### T924.2.2 [中][UI] `?hf=` リポジトリ名・ブランチ名の厳格バリデーション（パストラバーサル・プロトコル混入拒否）を強化 — 状態: **未着手**
##### T924.2.3 [中][テスト] `tests/contracts/markdown-check.ts` に SVG・数式・コードブロック・リンク経由の XSS 回帰テストを拡充 — 状態: **未着手**

### T925 [低][開発者体験][Python] モデル診断・トークン確率（Top-k / Logprobs）＆レイヤー検査ビューアの Python 実装 — 状態: **未着手**
- 背景: カスタムモデル検証や量子化比較時に、出力トークンごとの上位候補確率・エントロピー・層別 NaN/統計をブラウザ上で即座に確認できるようにする。

#### T925.1 [低][Python] Python 側 Top-k 確率・エントロピー・層別診断トレース API — 状態: **未着手**
##### T925.1.1 [低][Python] `generation.py`・`sampler.py` に任意有効化できる Top-k 候補確率・Logprobs・エントロピー出力フックを実装 — 状態: **未着手**
##### T925.1.2 [低][Python] 層別活性値レンジ（min/max/norm）と NaN/Inf 発生層を要約する診断ダンプ機能を実装 — 状態: **未着手**
##### T925.1.3 [低][テスト] `pytest` で Top-k 確率合計・エントロピー計算・NaN 検知精度を検証 — 状態: **未着手**

#### T925.2 [低][UI] トークン確率インスペクタと診断レポートコピー UI — 状態: **未着手**
##### T925.2.1 [低][UI] 回答トークンのホバー／タップで Top-5 候補・確率・生成 ms を表示するインスペクタ UI を実装 — 状態: **未着手**
##### T925.2.2 [低][UI] 層別診断サマリの表示パネルと JSON/Markdown コピーボタンを追加 — 状態: **未着手**
##### T925.2.3 [低][テスト] 診断モードオフ時のゼロオーバーヘッドとオン時の出力一致を検証 — 状態: **未着手**

### T926 [低][実機][Python] マルチ端末ベンチマーク JSON 集約（Python）と `docs/performance.md` 実測比較表の自動生成 — 状態: **未着手**
- 背景: `/benchmark/` の JSON エクスポート（`T895`）を Python で集約し、iPhone Safari・macOS・Chromebook・Linux・Windows の実測比較表を再現可能に維持する。

#### T926.1 [低][Python] `/benchmark/` JSON 集約・比較表生成スクリプトの実装 — 状態: **未着手**
##### T926.1.1 [低][Python] `docs/notes/benchmarks/*.json` の共通スキーマ検証と正規化ローダを実装 — 状態: **未着手**
##### T926.1.2 [低][Python] `scripts/summarize_benchmarks.py` で端末横断 Markdown 比較表・`--check` 差分検知を実装 — 状態: **未着手**
##### T926.1.3 [低][テスト] `pytest` で複数端末 JSON（`Run quick`・`Run all` 混在）の集計・欠損ハンドリングを検証 — 状態: **未着手**

#### T926.2 [低][ドキュメント] 実測アーカイブ拡充と `docs/performance.md` 同期 — 状態: **未着手**
##### T926.2.1 [低][記録] iPhone Safari（2026-12-10）をはじめ手元実機の JSON アーカイブを `docs/notes/benchmarks/` へ統一形式で保存 — 状態: **未着手**
##### T926.2.2 [低][ドキュメント] `docs/performance.md` の実測比較表を自動生成マーカー区間へ同期 — 状態: **未着手**
##### T926.2.3 [低][CI] `summarize_benchmarks.py --check` で `docs/performance.md` の手編集ドリフトを自動検知 — 状態: **未着手**

### T927 [低][UI][i18n] 3 ページ（チャット・`/benchmark/`・`/decide/`）の日英自動切替（i18n）とキーボード操作・a11y 完全対応 — 状態: **未着手**
- 背景: 画面文言に英語と日本語が混在しているため、ブラウザ言語に応じた日英切替とキーボード操作性を 3 ページ全体で統一する。

#### T927.1 [低][UI] 日英メッセージカタログ整備と自動・手動言語切替 — 状態: **未着手**
##### T927.1.1 [低][UI] チャット・`/benchmark/`・`/decide/` の全固定文言を抽出し日英メッセージ辞書（`ja`/`en`）を整備 — 状態: **未着手**
##### T927.1.2 [低][UI] `navigator.language` 初期判定・手動言語切替トグル・設定永続化を 3 ページへ実装 — 状態: **未着手**
##### T927.1.3 [低][テスト] 日英キー欠落・プレースホルダ不一致を検出する静的テストを追加 — 状態: **未着手**

#### T927.2 [低][UI] キーボードショートカットと a11y 検証拡充 — 状態: **未着手**
##### T927.2.1 [低][UI] 送信・生成停止（Esc）・モデル検索（`/`）・新規会話のキーボードショートカットとヘルプ一覧を実装 — 状態: **未着手**
##### T927.2.2 [低][UI] 3 ページの ARIA 属性・フォーカスリング・モーダルフォーカストラップを補完 — 状態: **未着手**
##### T927.2.3 [低][テスト] `tests/contracts/ui-a11y-check.ts` を `/benchmark/`・`/decide/` を含む 3 ページ全体へ拡張 — 状態: **未着手**

### T928 [中][Python][機能] ブラウザ内ローカル Embeddings 抽出と Python（NumPy）軽量文書 RAG — 状態: **未着手**
- 背景: すべてブラウザ内で完結する強みを活かし、手元のテキスト・Markdown・ソースコードに対して Python（NumPy）だけで高速なローカル検索＋根拠付き質問応答（RAG）を実現する。

#### T928.1 [中][Python] Python 正本での Embeddings 抽出・チャンク分割・コサイン類似度検索 — 状態: **未着手**
##### T928.1.1 [中][Python] `src/python/engine/embeddings.py` で hidden state の mean pooling・L2 正規化による埋め込み抽出を実装 — 状態: **未着手**
##### T928.1.2 [中][Python] `src/python/engine/rag.py` にオーバーラップ付き文書チャンク分割と NumPy ベクトル索引構築を実装 — 状態: **未着手**
##### T928.1.3 [中][Python] コサイン類似度 top-k 検索とコンテキスト長予算内に収める引用プロンプト組立を実装 — 状態: **未着手**

#### T928.2 [低][UI] ローカル文書ドロップ・検索ヒット表示 UI と検証 — 状態: **未着手**
##### T928.2.1 [低][UI] チャット画面への `.md` / `.txt` / コードファイル添付とインデックス進捗表示を実装 — 状態: **未着手**
##### T928.2.2 [低][UI] 回答下部への引用チャンク・類似度スコア折りたたみ表示を追加 — 状態: **未着手**
##### T928.2.3 [低][テスト] `pytest` でチャンク分割・検索再現率・プロンプト長上限遵守を検証 — 状態: **未着手**

### T929 [中][Python][エージェント] 既存 Pyodide サンドボックスを活用したローカル Code Interpreter（Python ツール呼び出し） — 状態: **未着手**
- 背景: `pyodide-llm` 自体が Pyodide（Python＋NumPy）をブラウザ内で動かしているため、モデルの関数呼び出し結果を外部サーバなしでローカル Python 実行し回答精度を高められる。

#### T929.1 [中][Python] Python ツール呼び出しプロトコルと安全実行ラッパ — 状態: **未着手**
##### T929.1.1 [中][Python] `src/python/engine/tools.py` で Python コード実行要求の抽出・結果再注入ループを実装 — 状態: **未着手**
##### T929.1.2 [中][Python] 許可モジュール制限（`math`・`numpy`・`json` 等）と AST 危険構文拒否ガードを実装 — 状態: **未着手**
##### T929.1.3 [中][Python] 実行時間上限・標準出力バイト上限・例外整形を備えたサンドボックス実行ラッパを実装 — 状態: **未着手**

#### T929.2 [低][UI] ツール実行承認トグル・結果表示 UI と検証 — 状態: **未着手**
##### T929.2.1 [低][UI] チャット画面に Python 実行オン／オフ（既定オフ）と実行前手動承認ダイアログを追加 — 状態: **未着手**
##### T929.2.2 [低][UI] 実行コード・標準出力・エラーの折りたたみ結果カード表示を実装 — 状態: **未着手**
##### T929.2.3 [低][テスト] `pytest` で算術・集計ツール呼び出しラウンドトリップとタイムアウト／危険構文遮断を検証 — 状態: **未着手**

### T930 [低][API][エコシステム] OpenAI 互換ストリーミング API ファサード（`chat.completions` 互換 JS/Python クライアント） — 状態: **未着手**
- 背景: 独自 Worker メッセージ形式を知らなくても既存アプリやスクリプトから `messages`・`stream: true` 形式で差し替え利用できるようにする。

#### T930.1 [低][Python] Python 側 OpenAI 互換リクエスト／チャンク整形 — 状態: **未着手**
##### T930.1.1 [低][Python] `src/python/engine/openai_compat.py` で `chat.completions` 互換リクエスト正規化と `usage` 集計を実装 — 状態: **未着手**
##### T930.1.2 [低][Python] `stream: true` 用の `chat.completion.chunk` デルタ生成と `finish_reason` 付与を実装 — 状態: **未着手**
##### T930.1.3 [低][テスト] `pytest` で非ストリーミング／ストリーミング双方の OpenAI スキーマ互換を検証 — 状態: **未着手**

#### T930.2 [低][API] 薄いブラウザクライアントラッパと利用例 — 状態: **未着手**
##### T930.2.1 [低][API] Worker を包む薄い `createLocalClient()`（`chat.completions.create()`・`AbortSignal` 対応）を公開 — 状態: **未着手**
##### T930.2.2 [低][テスト] ブラウザクライアントのストリーミング・中断・エラー契約テストを追加 — 状態: **未着手**
##### T930.2.3 [低][ドキュメント] 外部アプリからの差し替え利用サンプルと API リファレンスを整備 — 状態: **未着手**

### T931 [中][信頼性][実機] OPFS 途中中断キャッシュの自動修復・GC とモバイルサーマルスロットル適応制御 — 状態: **未着手**
- 背景: iPhone Safari でダウンロードや変換の途中にタブが落とされると不完全な OPFS チャンクが残りストレージを圧迫する。また長時間生成時の熱垂れにも適応する必要がある。

#### T931.1 [中][OPFS] 不完全・孤立 OPFS キャッシュの自動検知とガベージコレクション — 状態: **未着手**
##### T931.1.1 [中][Python] チェックポイントマニフェスト（チャンク数・合計バイト・版）の整合検証ロジックを Python で実装 — 状態: **未着手**
##### T931.1.2 [中][Worker] 起動時の孤立・途中中断 OPFS チャンク自動検出と安全ガベージコレクションを実装 — 状態: **未着手**
##### T931.1.3 [中][UI] OPFS 管理 UI へ破損キャッシュ修復・ワンクリック再取得導線と契約テストを追加 — 状態: **未着手**

#### T931.2 [低][実機] モバイル連続生成時のサーマルスロットル検知と適応制御 — 状態: **未着手**
##### T931.2.1 [低][Python] 生成中の直近 tok/s 移動平均から熱垂れ低下を検知するロジックを Python 側へ実装 — 状態: **未着手**
##### T931.2.2 [低][実機] 熱垂れ検知時のスレッド数／バッチ負荷緩和と控えめな状態表示を実装 — 状態: **未着手**
##### T931.2.3 [低][テスト] 擬似遅延データによる検知・緩和・回復判定の `pytest` 単体テストを追加 — 状態: **未着手**

### T932 [低][OPFS][UX] 変換済み OPFS モデルのファイル書き出し／再取り込みとカスタム設定プリセット共有 — 状態: **未着手**
- 背景: ブラウザ内で時間のかかる変換を終えたモデルを別端末（PC→iPhone 等）へ再変換なしで持ち運べるようにし、カスタム設定も共有可能にする。

#### T932.1 [低][OPFS] 変換済みチェックポイントの書き出し・再取り込み — 状態: **未着手**
##### T932.1.1 [低][OPFS] OPFS 保存済みチェックポイント＋マニフェストのストリーミングファイル書き出しを実装 — 状態: **未着手**
##### T932.1.2 [低][OPFS] 書き出しファイルのハッシュ・版整合検証付き OPFS 再取り込みを実装 — 状態: **未着手**
##### T932.1.3 [低][テスト] 書き出し→削除→再取り込み→推論一致の E2E 検証を追加 — 状態: **未着手**

#### T932.2 [低][UX] カスタムプリセット（モデル・システムプロンプト・生成設定）の URL / JSON 共有 — 状態: **未着手**
##### T932.2.1 [低][Python] プリセット定義（モデル・システムプロンプト・生成パラメータ）のシリアライズ・バリデーションを Python で実装 — 状態: **未着手**
##### T932.2.2 [低][UI] プリセット保存・URL コピー・JSON 読み込み導線を UI へ追加 — 状態: **未着手**
##### T932.2.3 [低][テスト] プリセット URL 復元と不正パラメータ拒否の単体・E2E テストを追加 — 状態: **未着手**

### T933 [低][UI][Python] 2 モデル／量子化方式の同一プロンプト比較モード（出力・tok/s・TTFT 並列比較） — 状態: **未着手**
- 背景: 224 モデル・17 量子化形式の中から用途に合うモデルを選びやすくするため、省メモリな逐次実行による 2 モデル比較モードを用意する。

#### T933.1 [低][Python] 比較セッション管理と差分・速度サマリ整形 — 状態: **未着手**
##### T933.1.1 [低][Python] `src/python/engine/compare.py` で 2 モデル実行セッション状態とメトリクス（TTFT・tok/s・メモリ）記録を実装 — 状態: **未着手**
##### T933.1.2 [低][Python] 出力差分サマリと Markdown 比較表エクスポータを実装 — 状態: **未着手**
##### T933.1.3 [低][テスト] `pytest` で比較レポート生成・片側失敗／欠損ケースを検証 — 状態: **未着手**

#### T933.2 [低][UI] 省メモリ逐次実行 2 ペイン比較 UI — 状態: **未着手**
##### T933.2.1 [低][UI] モデル A 実行→メモリ完全解放→モデル B 実行の省メモリ逐次オーケストレーションを実装 — 状態: **未着手**
##### T933.2.2 [低][UI] 2 ペイン並列出力表示・速度比較バッジ・Markdown コピーボタンを実装 — 状態: **未着手**
##### T933.2.3 [低][テスト] 比較モードの基本動作・途中中断キャンセルをブラウザテストで検証 — 状態: **未着手**

### T934 [低][UX][音声] ブラウザ標準 Web Speech API（音声入力・文単位ストリーミング読み上げ）によるゼロ容量ハンズフリー対話 — 状態: **未着手**
- 背景: 重量級ニューラル TTS（`T881` 見送り）と異なり追加モデル容量 0 MB のブラウザ標準 API を使い、モバイルでのハンズフリー対話を提供する。

#### T934.1 [低][Python] 日本語・英語の文境界ストリーミング分割（`sentence_stream.py`） — 状態: **未着手**
##### T934.1.1 [低][Python] `src/python/engine/sentence_stream.py` で日英句点・改行による文境界ストリーミングバッファを実装 — 状態: **未着手**
##### T934.1.2 [低][Python] コードブロック・URL・Markdown 記号の読み上げ除外フィルタを実装 — 状態: **未着手**
##### T934.1.3 [低][テスト] `pytest` で日英混在・Markdown 記号・省略記号を含む文分割境界を検証 — 状態: **未着手**

#### T934.2 [低][UI] マイク入力・自動読み上げトグルと非対応ブラウザ安全フォールバック — 状態: **未着手**
##### T934.2.1 [低][UI] `SpeechRecognition` 音声入力ボタンと発話確定送信フローを実装 — 状態: **未着手**
##### T934.2.2 [低][UI] `speechSynthesis` 文単位読み上げキュー・停止制御（既定オフ・非対応環境では自動非表示）を実装 — 状態: **未着手**
##### T934.2.3 [低][テスト] モック API による音声開始・中断・非対応フォールバックの契約テストを追加 — 状態: **未着手**

### T935 [中][Python][CLI] `python -m pyodide_llm` 統合 CLI（対話・一括翻訳・変換・評価）の整備 — 状態: **未着手**
- 背景: Python 正本アーキテクチャを活かし、ブラウザと同じ `src/python/`＋`simdkernel.so` をローカル CPython から統一 CLI で直接実行・デバッグ・バッチ処理できるようにする。

#### T935.1 [中][Python] サブコマンド CLI 実装とネイティブカーネル自動検出 — 状態: **未着手**
##### T935.1.1 [中][Python] `python -m pyodide_llm` の引数解析基盤と `chat`・`translate` サブコマンドを実装 — 状態: **未着手**
##### T935.1.2 [中][Python] `convert`・`eval` サブコマンドと共通モデル解決オプションを実装 — 状態: **未着手**
##### T935.1.3 [中][Python] ローカルビルド済み `simdkernel.so` の自動検出と純 NumPy フォールバック切替を整備 — 状態: **未着手**

#### T935.2 [低][テスト] パイプ入出力・JSON 出力対応と `pytest` CLI 検証 — 状態: **未着手**
##### T935.2.1 [低][Python] 標準入力パイプからの一括翻訳・バッチ処理モードを実装 — 状態: **未着手**
##### T935.2.2 [低][Python] `--json` 機械可読出力と適切な終了コード設計を実装 — 状態: **未着手**
##### T935.2.3 [低][テスト] `tests/unit/` に全サブコマンド・パイプ・エラー終了の `pytest` 検証を追加 — 状態: **未着手**

### T936 [低][推論][Python] コンテキスト長超過時の自動スライドウィンドウ／Attention Sink 圧縮の Python 実装 — 状態: **未着手**
- 背景: 長時間チャットで `seq_len` 上限へ到達した際にシステムプロンプトを失わず安全に会話を継続できるよう Python 正本でコンテキスト管理を実装する。

#### T936.1 [低][Python] Attention Sink（先頭保持）＋KV スライド／中間要約圧縮（`context_window.py`） — 状態: **未着手**
##### T936.1.1 [低][Python] `src/python/engine/context_window.py` で Attention Sink（先頭システムトークン保持）境界計算を実装 — 状態: **未着手**
##### T936.1.2 [低][Python] ローリング KV スライド・RoPE 位置再計算・中間ターン要約圧縮フォールバックを実装 — 状態: **未着手**
##### T936.1.3 [低][テスト] `pytest` で `seq_len` 超過時の位置整合・RoPE 位相・システム指示維持を検証 — 状態: **未着手**

#### T936.2 [低][UI] コンテキスト残量バーと自動圧縮通知表示 — 状態: **未着手**
##### T936.2.1 [低][UI] チャット入力欄付近に現在トークン数／上限ゲージを表示 — 状態: **未着手**
##### T936.2.2 [低][UI] 自動圧縮発生時の控えめなトースト通知と圧縮件数表示を実装 — 状態: **未着手**
##### T936.2.3 [低][テスト] ゲージ更新と圧縮イベント表示の契約テストを追加 — 状態: **未着手**

### T937 [低][推論][Python] ローカル LoRA アダプタ（`.safetensors`）の変換時マージ（Python 正本） — 状態: **未着手**
- 背景: 10〜50 MB 程度の軽量 LoRA アダプタをベースモデルへ Python 変換時にマージ（$W' = W + (\alpha / r) B A$）できるようにし、特化型日本語・コードモデルの導入コストを下げる。

#### T937.1 [低][Python] LoRA メタ解析と変換時マージ（`src/python/convert/lora.py`） — 状態: **未着手**
##### T937.1.1 [低][Python] `src/python/convert/lora.py` で `adapter_config.json`（`r`・`lora_alpha`・`target_modules`）解析を実装 — 状態: **未着手**
##### T937.1.2 [低][Python] `lora_A`/`lora_B` のスケーリング加算マージ（$W' = W + (\alpha / r) B A$）と再量子化パイプラインを実装 — 状態: **未着手**
##### T937.1.3 [低][テスト] `pytest` で小規模ダミーモデルに対する LoRA マージ後の FP32 リファレンス数値一致を検証 — 状態: **未着手**

#### T937.2 [低][UI] `?lora=` / ローカル LoRA ファイル指定導線 — 状態: **未着手**
##### T937.2.1 [低][UI] URL パラメータ（`?lora=`）とカスタムモデル設定欄のローカル LoRA ファイル指定導線を実装 — 状態: **未着手**
##### T937.2.2 [低][OPFS] ベースモデルと衝突しない LoRA ハッシュ付き OPFS キャッシュ鍵分離を実装 — 状態: **未着手**
##### T937.2.3 [低][テスト] LoRA 指定時のキャッシュ鍵分離・マージ済み再起動の E2E 検証を追加 — 状態: **未着手**

### T938 [低][品質][Python] Python コードベース厳格化（`pyright` strict 化・`ruff` 拡充・500 行超モジュール分割） — 状態: **未着手**
- 背景: `T966`〜`T971` で Python をプロジェクトの単一正本とするのに合わせ、`src/python/` 自体の型安全性とモジュール粒度を引き上げる。

#### T938.1 [低][Python] `pyright`・`ruff` ルール強化と型注釈補完 — 状態: **未着手**
##### T938.1.1 [低][Python] `pyproject.toml` の `pyright` 厳格度・`ruff` ルールを段階引き上げする設定を整備 — 状態: **未着手**
##### T938.1.2 [低][Python] `src/python/` の未注釈関数・暗黙 `Any`・`per-file-ignores` を順次解消 — 状態: **未着手**
##### T938.1.3 [低][CI] `npm run lint`（`ruff`＋`pyright`）で Python 型・品質回帰を常時ブロック — 状態: **未着手**

#### T938.2 [低][整理] 500 行超の `src/python/` 肥大モジュール分割 — 状態: **未着手**
##### T938.2.1 [低][整理] `mmproj.py`（576 行）・`document.py`（560 行）を責務別サブモジュールへ分割 — 状態: **未着手**
##### T938.2.2 [低][整理] `conduct.py`（524 行）・`layouts.py`（506 行）を責務別サブモジュールへ分割 — 状態: **未着手**
##### T938.2.3 [低][テスト] 分割後の全 `pytest`・`scripts/python_archive.py`・ブラウザ E2E 通過を確認 — 状態: **未着手**

### T939 [低][ドキュメント][運用] `CHANGELOG.md` 自動生成（Python）とコントリビュータ向けドキュメント最新化 — 状態: **未着手**
- 背景: 875 件超の完了アーカイブ（`docs/tasks/T*.md`）から主要マイルストーンを自動要約し、Python 正本構成に合わせた開発ガイドを最新維持する。

#### T939.1 [低][Python] `docs/tasks/T*.md` からの `CHANGELOG.md` 自動生成 — 状態: **未着手**
##### T939.1.1 [低][Python] `docs/tasks/T*.md` から日付・タグ・要約を抽出するパーサを `scripts/gen_changelog.py` に実装 — 状態: **未着手**
##### T939.1.2 [低][Python] 日付・領域別の再現可能な `CHANGELOG.md` 出力と `--check` 差分検査を実装 — 状態: **未着手**
##### T939.1.3 [低][テスト] `pytest` で `gen_changelog.py --check` と出力決定論性を検証 — 状態: **未着手**

#### T939.2 [低][ドキュメント] `docs/notes/adding/` の Python 正本対応とリンク切れ自動検査 — 状態: **未着手**
##### T939.2.1 [低][ドキュメント] `docs/notes/adding/`（モデル家族・量子化・カーネル追加ガイド）を最新構成へ更新 — 状態: **未着手**
##### T939.2.2 [低][テスト] `docs/` 全体の内部相対リンク切れ・孤立ページを検出する `pytest` 検査を追加 — 状態: **未着手**
##### T939.2.3 [低][CI] リンク切れ・`CHANGELOG.md` 鮮度チェックを CI へ編入 — 状態: **未着手**

### T940 [低][コンテナ][Python] `Dockerfile` マルチステージ軽量化・`.dockerignore` 追加・COI 対応 Python 静的サーバ化 — 状態: **未着手**
- 背景: 現行 `Dockerfile` は `.dockerignore` がなく `.git/` や `node_modules/` を含む単一 `node:26` イメージ上で `npm run preview` を起動している。セルフホスト配信を軽量・安全にする。

#### T940.1 [低][コンテナ] `.dockerignore` 追加と `Dockerfile` マルチステージビルド化 — 状態: **未着手**
##### T940.1.1 [低][コンテナ] `.dockerignore` を追加し `.git/`・`node_modules/`・`.tmp/`・`.venv/`・ローカルチェックポイントの混入を排除 — 状態: **未着手**
##### T940.1.2 [低][コンテナ] `Dockerfile` をビルド段（Node＋Python）と軽量実行段（Python slim＋`dist/` のみ）のマルチステージへ分割 — 状態: **未着手**
##### T940.1.3 [低][テスト] コンテナイメージサイズ削減量と非 root ユーザ実行・起動ヘルスチェックを検証 — 状態: **未着手**

#### T940.2 [低][Python] COI ヘッダ付与 Python 静的サーバ（`scripts/serve_dist.py`） — 状態: **未着手**
##### T940.2.1 [低][Python] `COOP: same-origin`・`COEP: require-corp`・MIME 型（`.wasm`/`.js`/`.mjs`）を返す `scripts/serve_dist.py` を実装 — 状態: **未着手**
##### T940.2.2 [低][セキュリティ] パストラバーサル拒否・ディレクトリ一覧無効化・任意ポート指定を実装 — 状態: **未着手**
##### T940.2.3 [低][テスト] `pytest` で COI ヘッダ付与・404・パストラバーサル拒否を検証 — 状態: **未着手**

### T941 [低][WebGPU][推論] `docs/webgpu.md` 除外条件の段階解消（Gemma 2 `SOFTCAP` Attention と Safari 小モデル GPU 配置） — 状態: **未着手**
- 背景: `docs/webgpu.md` の除外条件のうち、Gemma 2 `SOFTCAP` Attention は CPU 固定のままであり、また Safari は `navigator.deviceMemory` 不明のため `maxBufferSize`（683 MiB）に余裕で収まる小モデルでも埋め込み／分類器が GPU へ乗らない。

#### T941.1 [低][WebGPU] Gemma 2 `SOFTCAP` Attention の WebGPU シェーダ対応 — 状態: **未着手**
##### T941.1.1 [低][WebGPU] Attention シェーダへ `tanh(score / cap) * cap` の `SOFTCAP` 経路を追加 — 状態: **未着手**
##### T941.1.2 [低][WebGPU] `docs/webgpu.md` の除外条件から Gemma 2 `SOFTCAP` を解除し GPU ルーティングを有効化 — 状態: **未着手**
##### T941.1.3 [低][CI] Dawn CI（`gpu-prompt.yml`）で Gemma 2 `SOFTCAP` Attention の CPU 対比数値一致を検証 — 状態: **未着手**

#### T941.2 [低][WebGPU][実機] Safari（`deviceMemory` 不明）での `maxBufferSize` 基準による小モデル埋め込み／分類器 GPU 配置 — 状態: **未着手**
##### T941.2.1 [低][Python] `adapter.limits.maxBufferSize` に対する安全な余裕率で小モデルの埋め込み／分類器 GPU 配置を許可する判定を実装 — 状態: **未着手**
##### T941.2.2 [低][テスト] `gpufit` 単体テストで Safari 模擬条件（`deviceMemory=undefined`, `maxBufferSize=683 MiB`）の配置判定を検証 — 状態: **未着手**
##### T941.2.3 [低][ドキュメント] `docs/webgpu.md` の除外条件一覧を最新挙動へ更新 — 状態: **未着手**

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

### T943 [中][信頼性][マルチタブ] Web Locks API・`BroadcastChannel` によるマルチタブ排他制御と OPFS・メモリ競合防止 — 状態: **未着手**
- 背景: 現在 `navigator.locks`・`BroadcastChannel` が未導入のため、複数タブを同時に開くと OPFS 書き込み破損や大型モデル二重ロードによる OOM / Jetsam クラッシュが起こり得る。

#### T943.1 [中][Python][OPFS] ロック契約の Python 正本定義と OPFS 書き込み排他（Web Locks API） — 状態: **未着手**
##### T943.1.1 [中][Python] ロック種別（`opfs-write:<model_id>`・`opfs-gc`・`active-inference`）とタブ間イベント契約を Python 正本で定義 — 状態: **未着手**
##### T943.1.2 [中][ランタイム] ダウンロード・変換・キャッシュ削除・GC 処理へ `navigator.locks.request()` 排他制御を薄い JS グルーで組み込み — 状態: **未着手**
##### T943.1.3 [中][テスト] ロック競合時の待機・タイムアウト・非対応環境フォールバックの単体テストを追加 — 状態: **未着手**

#### T943.2 [中][UI][テスト] `BroadcastChannel` タブ間同期と二重ロード OOM 防止 — 状態: **未着手**
##### T943.2.1 [中][UI] 別タブでのモデル保存・削除・会話更新をリアルタイム反映する `BroadcastChannel` 通知を実装 — 状態: **未着手**
##### T943.2.2 [中][UI] 他タブで大型モデル推論中（アクティブリース保持中）の警告表示と安全アンロード誘導を実装 — 状態: **未着手**
##### T943.2.3 [中][テスト] 2 コンテキスト同時書き込み・同時ロードを模擬した Playwright E2E テストを追加 — 状態: **未着手**

### T944 [中][Python][エージェント] 汎用 Tool Calling / Function Calling プロトコルとマルチターンツール実行ループの Python 正本実装 — 状態: **未着手**
- 背景: `T916`（文法制約サンプリング）・`T929`（Pyodide Code Interpreter）とは独立に、複数モデル系列のツール呼び出し書式を統一的に解析・実行する汎用 Function Calling 基盤が未整備である。

#### T944.1 [中][Python] モデル系列別ツール呼び出しパーサ＆フォーマッタ（`src/python/engine/tool_calling.py`） — 状態: **未着手**
##### T944.1.1 [中][Python] Qwen2.5/Qwen3（`<tool_call>`）・Llama 3.2/3.3（`<|python_tag|>`）・Gemma/Phi 系のツール定義フォーマットを `src/python/engine/tool_calling.py` に実装 — 状態: **未着手**
##### T944.1.2 [中][Python] ストリーミング／完了出力からの構造化ツール呼び出しパーサを実装 — 状態: **未着手**
##### T944.1.3 [中][Python] `T916` と連携したツール引数 JSON Schema 検証・自動リトライ制御と `pytest` 網羅テストを追加 — 状態: **未着手**

#### T944.2 [中][Python][UI] ローカルツールレジストリ・安全実行ループ・UI 統合 — 状態: **未着手**
##### T944.2.1 [中][Python] OpenAI `tools` / `tool_choice` 互換スキーマで Python／JS ツールを登録・ディスパッチするマルチターン実行ループを実装 — 状態: **未着手**
##### T944.2.2 [中][UI] 組み込み安全ツール（計算・日時・OPFS 文書検索）とチャット UI でのツール呼び出し引数／結果の折りたたみ表示を追加 — 状態: **未着手**
##### T944.2.3 [中][テスト] マルチターンツール呼び出し・最大反復上限・失敗時安全復帰の E2E テストを追加 — 状態: **未着手**

### T945 [低][マルチモーダル][Python] Gemma 4 Audio Tower 等に向けたブラウザ音声入力（PCM／メルスペクトログラム）パイプライン — 状態: **未着手**
- 背景: `T934`（Web Speech API によるテキスト音声入出力）とは別に、Gemma 4 の Audio Tower 等へ音声テンソルを直接渡すネイティブ音声マルチモーダル入力経路が未実装である。

#### T945.1 [低][Python] Python 音声前処理とモデル変換対応 — 状態: **未着手**
##### T945.1.1 [低][Python] 16 kHz モノラル PCM リサンプリングと対数メルスペクトログラム変換を NumPy（`src/python/engine/audio.py`）に実装 — 状態: **未着手**
##### T945.1.2 [低][Python] `convert/families/gemma4.py` の Audio Tower 重み変換・メタデータ出力を実装 — 状態: **未着手**
##### T945.1.3 [低][テスト] 合成正弦波・音声フィクスチャによるメル特徴量・Audio Tower 参照一致 `pytest` を追加 — 状態: **未着手**

#### T945.2 [低][UI][テスト] ブラウザ音声取り込み（ファイル・マイク）と推論接続 — 状態: **未着手**
##### T945.2.1 [低][UI] Web Audio API（`AudioContext.decodeAudioData`・マイク録音）で `.wav`/`.mp3`/`.webm` を Float32 PCM 化し Worker へ転送する薄いグルーを実装 — 状態: **未着手**
##### T945.2.2 [低][UI] 音声長さ上限ガード・波形プレビュー・チャット添付 UI を実装 — 状態: **未着手**
##### T945.2.3 [低][テスト] 音声添付・長さ超過拒否・推論接続の単体／統合テストを追加 — 状態: **未着手**

### T946 [中][品質][Python] Python 単体テスト未網羅モジュール（33 本）のカバレッジ補完とブランチカバレッジ閾値ゲート導入 — 状態: **未着手**
- 背景: `src/python/` のうち 33 モジュールに直接対応する単体テストファイルが無く、`pyproject.toml` にカバレッジ計測設定も未導入である。Python 正本化（`T966`〜`T971`）の安全網としてテスト網羅率を引き上げる。

#### T946.1 [中][Python] `coverage.py` 計測基盤と未網羅モジュールの棚卸し — 状態: **未着手**
##### T946.1.1 [中][Python] `pyproject.toml` に `[tool.coverage.run]` / `[tool.coverage.report]` 設定を追加 — 状態: **未着手**
##### T946.1.2 [中][Python] `src/python/` 全体の行・分岐カバレッジ現状レポートを自動算出し未網羅箇所を可視化 — 状態: **未着手**
##### T946.1.3 [中][Python] 直接テスト欠落 33 モジュール（`convert/` 12 本・`engine/` 21 本）の優先順位と目標カバレッジ表を策定 — 状態: **未着手**

#### T946.2 [中][テスト][CI] 欠落テストの段階追加と CI ラチェットゲート導入 — 状態: **未着手**
##### T946.2.1 [中][テスト] `convert/` 未網羅モジュール（`config`/`family`/`gguf_tokenizer`/`grids`/`mlx`/`readers`/`stream`/`vocabulary` 等）の境界値・異常系 `pytest` を追加 — 状態: **未着手**
##### T946.2.2 [中][テスト] `engine/` 未網羅モジュール（`decide`/`generation`/`layers`/`layouts`/`model`/`modelforward`/`packing`/`sampler`/`video` 等）の決定論的検証 `pytest` を追加 — 状態: **未着手**
##### T946.2.3 [中][CI] 最小カバレッジ下限（ラチェット方式）チェックを CI へ組み込み — 状態: **未着手**

### T947 [低][WASM][性能] `kernels/` ビルド最適化（`wasm-opt`・サイズ予算）と `wasm64`（4 GiB 超アドレス空間）自動回帰ハーネス拡充 — 状態: **未着手**
- 背景: `kernels/build.py` は `asc -O3` のみで後段 `wasm-opt` やバイナリサイズ予算チェックを持たず、`kernels/wasm64.ts` の AssemblyScript パッチもバージョン更新時の破損検知が薄い。

#### T947.1 [低][WASM] `kernels/build.py` のサイズ計測と `wasm-opt` 適用検証 — 状態: **未着手**
##### T947.1.1 [低][Python] 全出力 `.wasm` / `.so`（標準・relaxed・shared・wasm64）のサイズとセクション構成を出力・予算検査する機能を `kernels/build.py` へ追加 — 状態: **未着手**
##### T947.1.2 [低][WASM] `wasm-opt`（SIMD / relaxed SIMD / memory64 フラグ付き）の速度・サイズ効果ベンチを実施 — 状態: **未着手**
##### T947.1.3 [低][WASM] `dylink.0` 非破壊・data セクション不在を維持した `wasm-opt` 安全適用を `kernels/build.py` へ組み込み — 状態: **未着手**

#### T947.2 [低][WASM][テスト] `wasm64` 境界回帰と AssemblyScript パッチ契約テスト — 状態: **未着手**
##### T947.2.1 [低][テスト] `>4 GiB` 仮想オフセット（`BigInt` ポインタ演算）での `mul_mat_vec`・`flash_attn`・`blocks` アドレス計算回帰テストを追加 — 状態: **未着手**
##### T947.2.2 [低][テスト] AssemblyScript 更新時に `kernels/wasm64.ts` の `afterParse` / `afterCompile` パッチ破損を即検知する契約テストを追加 — 状態: **未着手**
##### T947.2.3 [低][CI] `wasm64` 境界テストとバイナリサイズ予算チェックを CI へ編入 — 状態: **未着手**

### T948 [中][UX][Python] ローカル `.gguf`／HF モデルフォルダのブラウザ直接読込（File System Access API）とカスタム HF ミラー対応 — 状態: **未着手**
- 背景: 外部ネットワークを介さず手元の `.gguf` ファイルやダウンロード済み Hugging Face モデルフォルダをブラウザへ直接読み込む経路（`showDirectoryPicker` / `webkitdirectory`）およびカスタム HF ミラー（`?hf_endpoint=`）指定が未実装である。

#### T948.1 [中][Python][UI] ローカル `.gguf` 単体／モデルフォルダ直接読込パイプライン — 状態: **未着手**
##### T948.1.1 [中][UI] ファイルドロップ・`showDirectoryPicker`・`<input webkitdirectory>` フォールバックのローカル選択 UI を実装 — 状態: **未着手**
##### T948.1.2 [中][Python] `src/python/convert/sources.py` へローカル File/Blob ストリームソースを追加 — 状態: **未着手**
##### T948.1.3 [中][Worker] ローカル `.gguf`・HF フォルダを OPFS へ直接変換・保存する経路と進捗表示を実装 — 状態: **未着手**

#### T948.2 [低][Python][設定] カスタム HF ミラー（`?hf_endpoint=` / 設定欄）と安全検証 — 状態: **未着手**
##### T948.2.1 [低][Python] 許可スキーム（`https://`・`http://localhost`）検証付きのミラー URL 解決ロジックを Python 正本で実装 — 状態: **未着手**
##### T948.2.2 [低][UI] `?hf_endpoint=` URL パラメータおよび設定欄のミラー指定 UI を追加 — 状態: **未着手**
##### T948.2.3 [低][テスト] ローカル `.gguf`・フォルダ読込およびミラー URL 解決（不正スキーム拒否含む）の単体・E2E テストを追加 — 状態: **未着手**

### T949 [低][UX][Python] チャットメッセージの編集・再生成・会話分岐（ブランチ切替）とシステムプロンプトテンプレート集 — 状態: **未着手**
- 背景: `T915`（会話永続化・マルチスレッド）とは別に、単一会話内でのユーザー発話編集・応答再生成・分岐比較（`< 1/2 >`）および用途別システムプロンプトテンプレート管理が未実装である。

#### T949.1 [低][Python] 会話ツリー（ブランチ）モデルとシリアライズの Python 正本実装 — 状態: **未着手**
##### T949.1.1 [低][Python] 親子ノード ID を持つ会話分岐データ構造とアクティブパス復元を Python 正本で実装 — 状態: **未着手**
##### T949.1.2 [低][Python] ブランチ切替時の Prefix KV 巻き戻し整合と JSON シリアライズを実装 — 状態: **未着手**
##### T949.1.3 [低][テスト] 分岐追加・編集・切替・JSON 往復の `pytest` 単体テストを追加 — 状態: **未着手**

#### T949.2 [低][UI] 編集・再生成・ブランチ切替 UI とシステムプロンプトテンプレート管理 — 状態: **未着手**
##### T949.2.1 [低][UI] メッセージ単位の編集・再生成・ブランチ切替（`< 1/2 >`）コントロールをチャット UI へ追加 — 状態: **未着手**
##### T949.2.2 [低][UI] 翻訳・要約・コードレビュー等のシステムプロンプトテンプレート保存・切替 UI を追加 — 状態: **未着手**
##### T949.2.3 [低][テスト] 編集再生成・ブランチ切替・テンプレート適用の Playwright E2E を追加 — 状態: **未着手**

### T950 [低][API][埋め込み] 外部静的サイト埋め込み用 Web Component（`<pyodide-llm-chat>`）と `iframe` / `postMessage` 安全ブリッジ — 状態: **未着手**
- 背景: `T930`（OpenAI 互換 JS/Python API）に加え、ブログやドキュメント等の外部静的サイトへ 1 タグでローカル LLM チャットを埋め込める Web Component と COI 境界対応 `postMessage` ブリッジを整備する。

#### T950.1 [低][API] `<pyodide-llm-chat>` Web Component と Shadow DOM スタイル隔離 — 状態: **未着手**
##### T950.1.1 [低][UI] 属性（`model`・`system-prompt`・`theme`・`max-tokens`）で設定できる軽量 `<pyodide-llm-chat>` Custom Element と Shadow DOM を実装 — 状態: **未着手**
##### T950.1.2 [低][ビルド] 外部サイト向けの単一 ESM バンドル出力設定を整備 — 状態: **未着手**
##### T950.1.3 [低][ドキュメント] 埋め込みサンプルページと導入ガイドを整備 — 状態: **未着手**

#### T950.2 [低][セキュリティ] `iframe` + `postMessage` オリジン検証付き通信ブリッジ — 状態: **未着手**
##### T950.2.1 [低][セキュリティ] 親ページが COI 非対応でも分離動作できるよう、厳格な `event.origin` 検証付き `postMessage` ブリッジを実装 — 状態: **未着手**
##### T950.2.2 [低][Python] `postMessage` の構造化メッセージ契約（要求・ストリーミング・中断・エラー）を Python 正本で定義 — 状態: **未着手**
##### T950.2.3 [低][テスト] 許可外オリジン拒否・ストリーミング応答・中断の Playwright E2E テストを追加 — 状態: **未着手**

### T951 [低][WebGPU][性能] WebGPU 共通 `GPUPipelineLayout` 共有と初回起動パイプライン並列コンパイル最適化（モバイルコールドスタート短縮） — 状態: **未着手**
- 背景: 現行の WebGPU パイプライン生成は個別に `layout: "auto"` を用いており、`createPipelineLayout` の共有や `createComputePipelineAsync` の並列化による初回モデル起動・シェーダコンパイル時間短縮の余地がある。

#### T951.1 [低][WebGPU] バインドグループレイアウト整理と共通 `GPUPipelineLayout` 導入 — 状態: **未着手**
##### T951.1.1 [低][Python] 共通バインドグループ構成（重み・活性・uniform・KV）のレイアウト定義を Python 静的メタ表（`T969` 連携）で整理 — 状態: **未着手**
##### T951.1.2 [低][WebGPU] `device.createPipelineLayout` の共有化を `src/runtime/gpu/` へ導入 — 状態: **未着手**
##### T951.1.3 [低][WebGPU] モデル起動時の `createComputePipelineAsync` 並列コンパイルキューを実装 — 状態: **未着手**

#### T951.2 [低][ベンチマーク][実機] パイプライン初期化時間の計測追加と回帰検証 — 状態: **未着手**
##### T951.2.1 [低][ベンチマーク] GPU モデル起動時のシェーダコンパイル・パイプライン生成時間（ms）を計測・出力する指標を追加 — 状態: **未着手**
##### T951.2.2 [低][CI] Dawn CI で `createPipelineLayout` 共有後の全シェーダ数値一致を検証 — 状態: **未着手**
##### T951.2.3 [低][実機] iPhone Safari・Android 実機でコールドスタート短縮効果（ms）を実測記録 — 状態: **未着手**

### T952 [低][UI][品質] `src/styles/`（1,166 行・`picker.css` 893 行）の責務分割・Biome CSS リント編入・モバイル幅はみ出し回帰検証 — 状態: **未着手**
- 背景: `src/styles/picker.css` が 893 行に肥大化しており、`biome.json` の検査対象にも `src/styles/*.css` が含まれていない。スタイル保守性とモバイル実機（375px / 390px 幅）の表示品質を底上げする。

#### T952.1 [低][UI][整理] `picker.css` のコンポーネント別分割と Biome CSS リント有効化 — 状態: **未着手**
##### T952.1.1 [低][UI] `src/styles/picker.css`（893 行）をカード・フィルタ・詳細・モーダル・共通 CSS カスタムプロパティへ分割 — 状態: **未着手**
##### T952.1.2 [低][UI] 4 CSS ファイル間の重複ルール・未使用セレクタを整理 — 状態: **未着手**
##### T952.1.3 [低][CI] `biome.json` に `src/styles/**/*.css` を追加し構文・重複プロパティ・未知単位を CI で自動検査 — 状態: **未着手**

#### T952.2 [低][テスト] モバイル画面幅（375px / 390px）の横スクロール・はみ出し自動検査 — 状態: **未着手**
##### T952.2.1 [低][テスト] チャット・モデルピッカー・`/benchmark/`・`/decide/` の 375px / 390px 幅で `scrollWidth <= clientWidth` を検証する Playwright テストを追加 — 状態: **未着手**
##### T952.2.2 [低][テスト] ダークモード／ライトモード切替時のコントラスト比・視認性回帰チェックを追加 — 状態: **未着手**
##### T952.2.3 [低][CI] モバイル幅はみ出し検証をブラウザ CI へ編入 — 状態: **未着手**

### T953 [高][信頼性][モバイル] モバイル実用耐障害性強化（`navigator.storage.persist()`・変換中 Wake Lock・`device.lost` 自動復帰） — 状態: **未着手**
- 背景: `navigator.storage.persist()` が未要求のため iOS Safari で 7 日未訪問の OPFS モデルが自動削除され得る。また `wakeLock`・`visibilitychange` は `/benchmark/` にしか無く、チャット画面での長時間ダウンロード／変換中の画面スリープ中断やバックグラウンド復帰時の WebGPU `device.lost` から自動復旧できない。

#### T953.1 [高][OPFS][モバイル] OPFS 永続化要求とダウンロード／変換中 Wake Lock 保護 — 状態: **未着手**
##### T953.1.1 [高][OPFS] 初回モデル保存時に `navigator.storage.persist()` を要求し、永続化状態と残容量をストレージ UI に表示 — 状態: **未着手**
##### T953.1.2 [高][モバイル] チャット画面のダウンロード・変換・長文生成中に Screen Wake Lock（`navigator.wakeLock`）を保持する管理ラッパを実装 — 状態: **未着手**
##### T953.1.3 [高][モバイル] `visibilitychange` 復帰時の Wake Lock 自動再取得と非対応ブラウザ安全フォールバックを実装 — 状態: **未着手**

#### T953.2 [高][WebGPU] バックグラウンド遷移・WebGPU `device.lost` からの自動復帰 — 状態: **未着手**
##### T953.2.1 [高][WebGPU] `device.lost` 発火時に Worker 側で WebGPU デバイスを再取得しモデルバッファを再構築する復帰経路を実装 — 状態: **未着手**
##### T953.2.2 [高][WebGPU] 再取得不能時に CPU 推論へ安全フォールバックしユーザーへ通知する経路を実装 — 状態: **未着手**
##### T953.2.3 [高][テスト] `device.lost` 擬似発火・復帰と Wake Lock 解放を検証する単体／Playwright テストを追加 — 状態: **未着手**

### T954 [中][Python][機能] `/decide/` ページの実推論接続（`engine/decide.py` 実評価・JSONL 一括評価・CSV/JSON 書き出し） — 状態: **未着手**
- 背景: 現行 `src/page/decide.tsx` はスキーマ検証と一様事前分布（`uniform`）プレビューに留まっており、`src/python/engine/decide.py`（`JointSchemaHead` / `PointerHead`）を使った実モデル推論・一括評価・結果出力に繋がっていない。

#### T954.1 [中][Python][Worker] `/decide/` から `engine/decide.py` への実推論パイプライン接続 — 状態: **未着手**
##### T954.1.1 [中][Python] Worker 経由で `evaluate_decision()`（`JointSchemaHead` / `PointerHead`）を呼び出すメッセージ契約を整備 — 状態: **未着手**
##### T954.1.2 [中][UI] `/decide/` ページへモデル読込状態・温度調整・実推論トリガを実装 — 状態: **未着手**
##### T954.1.3 [中][UI] 各選択肢の確率分布バー・確信度・推論レイテンシ表示を実装 — 状態: **未着手**

#### T954.2 [低][Python][UX] JSONL 一括評価と CSV / JSON 書き出し — 状態: **未着手**
##### T954.2.1 [低][Python] 複数レコードを含む JSONL を連続評価して集計（分布・平均確信度・レイテンシ）する処理を Python 正本で実装 — 状態: **未着手**
##### T954.2.2 [低][UI] 評価結果の CSV / JSON ダウンロード出力機能を実装 — 状態: **未着手**
##### T954.2.3 [低][テスト] `/decide/` 実推論・JSONL 一括評価・書き出しの契約・E2E テストを追加 — 状態: **未着手**

### T955 [中][Python][翻訳] 構造化ドキュメント翻訳（Markdown 構造保護・`.srt`/`.vtt` 字幕・`.json`/`.po` i18n・用語集適用） — 状態: **未着手**
- 背景: 現行 `src/python/engine/document.py` はプレーンテキスト段落分割のみを対象としており、Markdown コードブロック／URL 保護、字幕ファイル（`.srt`/`.vtt`）、多言語リソース（`.json`/`.po`）、用語集（Glossary）の一貫適用に対応していない。

#### T955.1 [中][Python] 構造保護パーサ＆再構成器（`src/python/engine/structured_doc.py`） — 状態: **未着手**
##### T955.1.1 [中][Python] Markdown（コードブロック・インラインコード・フロントマター・リンク URL 保護）の抽出・再構成を `src/python/engine/structured_doc.py` に実装 — 状態: **未着手**
##### T955.1.2 [中][Python] `.srt`/`.vtt` 字幕のタイムコード・キュー番号保持翻訳と `.json`/`.po` i18n キー＆プレースホルダ保護を実装 — 状態: **未着手**
##### T955.1.3 [中][Python] 用語集（CSV/TSV）の事前置換／プロンプト注入による訳語統一機能を実装 — 状態: **未着手**

#### T955.2 [低][UI][テスト] 構造化ファイル翻訳 UI とラウンドトリップ検証 — 状態: **未着手**
##### T955.2.1 [低][UI] 構造化ファイルのドロップ読込・原文／訳文対比プレビュー UI を実装 — 状態: **未着手**
##### T955.2.2 [低][UI] 翻訳済み構造化ファイルの形式保持ダウンロードと用語集ファイル指定導線を追加 — 状態: **未着手**
##### T955.2.3 [低][テスト] Markdown・`.srt`・`.vtt`・`.json`・`.po` の構造破壊ゼロを検証する `pytest` スイートを追加 — 状態: **未着手**

### T956 [中][Python][量子化] 汎用 FP8（E4M3 ブロック量子化）・AWQ / GPTQ 4-bit `safetensors` チェックポイントの Python 変換対応 — 状態: **未着手**
- 背景: 現行変換器では FP8 は `plamo3.py` 個別対応のみで、汎用 FP8 E4M3 ブロック量子化や Hugging Face 上で広く流通する AWQ / GPTQ 4-bit `safetensors` の直接変換経路が未整備である。

#### T956.1 [中][Python] 汎用 FP8 E4M3 ブロック量子化ローダの実装 — 状態: **未着手**
##### T956.1.1 [中][Python] `weight_scale_inv` を伴う FP8 E4M3（per-tensor / 128×128 ブロック）の NumPy 逆量子化を `src/python/convert/fp8.py` に実装 — 状態: **未着手**
##### T956.1.2 [中][Python] FP8 チェックポイントから Q4_K / int8 / MXFP4 へのストリーミング再パック変換を実装 — 状態: **未着手**
##### T956.1.3 [中][テスト] 小規模 FP8 テストテンソルによる数値一致・ストリーミング変換 `pytest` を追加 — 状態: **未着手**

#### T956.2 [中][Python] AWQ / GPTQ 4-bit `safetensors` 変換対応 — 状態: **未着手**
##### T956.2.1 [中][Python] AWQ / GPTQ 4-bit int32 パック（`qweight`・`qzeros`・`scales`）のアンパックを `src/python/convert/awq_gptq.py` に実装 — 状態: **未着手**
##### T956.2.2 [中][Python] グループサイズ別（g128 / g64）・`desc_act` 対応の再パック変換を実装 — 状態: **未着手**
##### T956.2.3 [中][テスト] 合成 AWQ / GPTQ チェックポイントに対する変換・推論一致 `pytest` を追加 — 状態: **未着手**

### T957 [低][アーキテクチャ][推論] DeepSeek 系 Multi-Head Latent Attention（MLA）層の Python 変換・推論・圧縮 KV キャッシュ対応 — 状態: **未着手**
- 背景: DeepSeek-V2 / V3 / R1 系の Multi-Head Latent Attention（MLA）は KV キャッシュを低ランク潜在ベクトルへ圧縮するためブラウザの RAM 制約と相性が極めて良いが、現状変換・推論とも未対応である。

#### T957.1 [低][Python] MLA 層定義・変換・NumPy 参照実装 — 状態: **未着手**
##### T957.1.1 [低][Python] `schema/families.json` と `src/python/convert/families/deepseek_mla.py` に `kv_a_proj_with_mqa`・`kv_b_proj`・decoupled RoPE の変換を追加 — 状態: **未着手**
##### T957.1.2 [低][Python] 圧縮潜在 KV キャッシュを用いた MLA 推論参照実装を `src/python/engine/mla.py` に実装 — 状態: **未着手**
##### T957.1.3 [低][テスト] 小規模ダミー MLA モデルでの参照数値一致 `pytest` を追加 — 状態: **未着手**

#### T957.2 [低][WASM][WebGPU] MLA 推論カーネル統合とメモリ削減効果計測 — 状態: **未着手**
##### T957.2.1 [低][WASM] 既存 WASM SIMD GEMV / FlashAttention カーネルへ MLA 低ランク投影・圧縮 KV 読み出しを接続 — 状態: **未着手**
##### T957.2.2 [低][WebGPU] WebGPU Attention パスへ MLA 圧縮 KV 読み出し対応を追加 — 状態: **未着手**
##### T957.2.3 [低][テスト] GQA 対比の KV メモリ削減率と参照数値一致を自動検証 — 状態: **未着手**

### T958 [低][音声][Python] 完全オフライン音声文字起こし（Whisper / Moonshine Encoder-Decoder ASR）の Python 変換・推論・字幕生成対応 — 状態: **未着手**
- 背景: `T934`（Web Speech API）はブラウザのクラウド音声認識に依存し、`T945` は Gemma 4 マルチモーダル入力向けである。音声データを端末外へ一切送らずに文字起こし・字幕（`.srt`/`.vtt`）生成できる軽量 ASR（Whisper tiny/base・Moonshine）経路を整備する。

#### T958.1 [低][Python] Whisper / Moonshine 変換器と Encoder-Decoder ASR 推論エンジン — 状態: **未着手**
##### T958.1.1 [低][Python] Whisper / Moonshine 重み変換器（`convert/families/whisper.py`）と対数メル入力前処理を実装 — 状態: **未着手**
##### T958.1.2 [低][Python] Audio Encoder・Cross-Attention Decoder・タイムスタンプトークン復号を `src/python/engine/asr.py` に実装 — 状態: **未着手**
##### T958.1.3 [低][テスト] 合成音声／短尺フィクスチャでの文字起こし・タイムスタンプ精度を `pytest` で検証 — 状態: **未着手**

#### T958.2 [低][UX] ブラウザ録音・音声ファイル文字起こしと `.srt`/`.vtt` 書き出し — 状態: **未着手**
##### T958.2.1 [低][UI] 音声ファイルドロップ／マイク録音からオフライン文字起こしを実行する UI を実装 — 状態: **未着手**
##### T958.2.2 [低][UI] タイムスタンプ付きテキスト表示と `.srt`/`.vtt` 字幕書き出しを実装 — 状態: **未着手**
##### T958.2.3 [低][連携] 生成した `.srt`/`.vtt` を `T955`（構造化ドキュメント翻訳）へ引き渡す連携導線とテストを追加 — 状態: **未着手**

### T959 [中][Python][推論] Python サンプラ拡充（`logit_bias`・`frequency_penalty`・複数停止文字列 `stop`・Mirostat v2・XTC） — 状態: **未着手**
- 背景: 現行 `src/python/engine/sampler.py` は `temperature`・`top_k`・`min_p`・`repetition`・`presence`・`DRY` に対応しているが、`logit_bias`・`frequency_penalty`・複数停止文字列（`stop`）・Mirostat v2・XTC が未実装であり、`T930`（OpenAI 互換 API）や翻訳・創作用途での制御幅が不足している。

#### T959.1 [中][Python] `src/python/engine/sampler.py` への新サンプリング制御追加 — 状態: **未着手**
##### T959.1.1 [中][Python] `logit_bias`（トークン ID 指定加減算）と `frequency_penalty` を `src/python/engine/sampler.py` に実装 — 状態: **未着手**
##### T959.1.2 [中][Python] マルチトークン停止文字列（`stop`）のストリーミング安全バッファ判定を実装 — 状態: **未着手**
##### T959.1.3 [低][Python] Mirostat v2（適応ターゲットエントロピー制御）と XTC（Exclude Top Choices）サンプラを実装 — 状態: **未着手**

#### T959.2 [低][UI][テスト] 詳細設定 UI・API パラメータ接続と決定論的テスト — 状態: **未着手**
##### T959.2.1 [低][UI] チャット設定欄および URL／API オプションへ停止文字列・`frequency_penalty`・Mirostat v2 指定を追加 — 状態: **未着手**
##### T959.2.2 [低][テスト] 固定ロジット入力での全サンプラ挙動（`logit_bias`・`frequency`・Mirostat・XTC）の `pytest` 網羅テストを追加 — 状態: **未着手**
##### T959.2.3 [低][テスト] ストリーミング停止文字列の分割境界・誤検出ゼロを `pytest` で検証 — 状態: **未着手**

### T960 [低][アーキテクチャ][Python] Llama 4（iRoPE・Chunked Attention・MoE Shared Expert）の Python 変換・推論対応 — 状態: **未着手**
- 背景: `schema/families.json` 現行 25 家族に Llama 4（`llama4_text`: Interleaved RoPE / NoPE 層・Chunked Local Attention・Shared + Routed MoE）が未収録であり、将来の中・小型派生モデル受け入れ準備を整える。

#### T960.1 [低][Python] Llama 4 スキーマ登録と変換器実装 — 状態: **未着手**
##### T960.1.1 [低][Python] `schema/families.json` と `src/python/convert/families/llama4.py` に iRoPE（NoPE 層フラグ）・Chunked Attention 変換を追加 — 状態: **未着手**
##### T960.1.2 [低][Python] Shared Expert + Routed MoE 重み変換とテンソル配置を追加 — 状態: **未着手**
##### T960.1.3 [低][Python] `engine/layers.py` へ NoPE 層・温度スケーリング Attention・Shared+Routed MoE 合算経路を実装 — 状態: **未着手**

#### T960.2 [低][テスト] 小規模合成 Llama 4 チェックポイントによる参照一致検証 — 状態: **未着手**
##### T960.2.1 [低][テスト] 小規模合成 Llama 4 チェックポイントによる変換→NumPy 推論 `pytest` を追加 — 状態: **未着手**
##### T960.2.2 [低][テスト] WASM / WebGPU 推論の数値一致契約テストを追加 — 状態: **未着手**
##### T960.2.3 [低][ドキュメント] `docs/notes/adding/family.md` と対応家族表を更新 — 状態: **未着手**

### T961 [低][アーキテクチャ][Python] 定数メモリ RNN アーキテクチャ（RWKV-7 Goose）の Python 変換・推論対応 — 状態: **未着手**
- 背景: RWKV-7（Goose）は KV キャッシュを持たず状態サイズがコンテキスト長に依存しない（$O(1)$ メモリ）ため、iPhone Safari や 4 GB Chromebook の長文処理と相性が良い。

#### T961.1 [低][Python] RWKV-7 変換器と状態遷移 NumPy 参照実装 — 状態: **未着手**
##### T961.1.1 [低][Python] `schema/families.json` と `src/python/convert/families/rwkv7.py` に RWKV-7 重み変換・状態レイアウト定義を追加 — 状態: **未着手**
##### T961.1.2 [低][Python] 時間混合（Generalized Delta Rule 状態更新）とチャネル混合を `src/python/engine/rwkv7.py` に実装 — 状態: **未着手**
##### T961.1.3 [低][テスト] 小規模ダミー RWKV-7 モデルの参照数値一致 `pytest` を追加 — 状態: **未着手**

#### T961.2 [低][WASM][テスト] 状態更新カーネル統合と長文メモリ一定性検証 — 状態: **未着手**
##### T961.2.1 [低][WASM] `kernels/kernel/stateful.ts` の状態更新カーネルへ RWKV-7 ステップを統合 — 状態: **未着手**
##### T961.2.2 [低][テスト] 4,096 トークン超の連続生成で追加 KV メモリ増加が 0 であることを自動検証 — 状態: **未着手**
##### T961.2.3 [低][ベンチマーク] 長文生成時の定数メモリ・tok/s 推移を計測し Transformer 系と比較記録 — 状態: **未着手**

### T962 [低][Python][量子化] Python 正本による重要度行列（`imatrix`）キャリブレーション量子化 — 状態: **未着手**
- 背景: 現行 `scripts/quantize.py` および `src/python/convert/` は一様な行単位最大値量子化のみを行っており、低ビット（Q4_K・int6・3 値・1-bit）での活性分布を考慮した重要度重み付き量子化（`imatrix`）が未実装である。

#### T962.1 [低][Python] キャリブレーション活性統計収集と `imatrix` 保存形式 — 状態: **未着手**
##### T962.1.1 [低][Python] キャリブレーションコーパスから各線形層入力の二乗平均（$E[x^2]$）を集計・保存する `scripts/calc_imatrix.py` を実装 — 状態: **未着手**
##### T962.1.2 [低][Python] `llama.cpp` 互換 `.imatrix` バイナリの読み込みパーサを実装 — 状態: **未着手**
##### T962.1.3 [低][テスト] 合成アクティベーションとダミー `.imatrix` バイナリの読込・集計 `pytest` を追加 — 状態: **未着手**

#### T962.2 [低][Python][評価] `imatrix` 重み付き量子化の組み込みと品質改善計測 — 状態: **未着手**
##### T962.2.1 [低][Python] `scripts/quantize.py`・`src/python/convert/superblocks.py` に重要度重み付きスケール最適化オプションを追加 — 状態: **未着手**
##### T962.2.2 [低][テスト] `imatrix` 重み適用後の量子化・逆量子化整合 `pytest` を追加 — 状態: **未着手**
##### T962.2.3 [低][評価] `T923` 品質回帰ベンチで `imatrix` 有無の Perplexity・日本語タスク改善幅を計測・記録 — 状態: **未着手**

### T963 [低][Python][検索] ローカル RAG 精度向上（Python BM25＋ベクトル Hybrid 検索 RRF と軽量 Cross-Encoder Reranker） — 状態: **未着手**
- 背景: `T928`（埋め込み＋コサイン類似度 RAG）だけでは固有名詞・型番・日本語複合語の完全一致検索や上位候補の精密再順位付けに限界がある。

#### T963.1 [低][Python] Python BM25 インデックスと Reciprocal Rank Fusion（RRF） — 状態: **未着手**
##### T963.1.1 [低][Python] 日本語文字 N-gram・英語空白トークン対応の軽量 BM25 検索器を `src/python/engine/rag_hybrid.py` に実装 — 状態: **未着手**
##### T963.1.2 [低][Python] BM25 と密ベクトル検索の Reciprocal Rank Fusion（RRF）統合ロジックを実装 — 状態: **未着手**
##### T963.1.3 [低][テスト] 日本語・英語混在文書セットで単一ベクトル検索対比の MRR / Recall@5 向上を `pytest` で検証 — 状態: **未着手**

#### T963.2 [低][Python] 軽量 Cross-Encoder Reranker（`bge-reranker` / `jina-reranker` 系）対応 — 状態: **未着手**
##### T963.2.1 [低][Python] 軽量 Cross-Encoder Reranker（`bge-reranker` / `jina-reranker` 系）のスコア算出・上位 K 件再順位付けを Python で実装 — 状態: **未着手**
##### T963.2.2 [低][UI] RAG 設定で「ベクトルのみ / Hybrid (BM25+Vector) / Reranker 有効」を切替可能にする — 状態: **未着手**
##### T963.2.3 [低][テスト] Reranker 有効時の順位改善・遅延予算を `pytest` で検証 — 状態: **未着手**

### T964 [低][Python][エコシステム] Model Context Protocol（MCP）連携（ローカル推論・翻訳の MCP サーバ公開と CLI 側 MCP ツール接続） — 状態: **未着手**
- 背景: `T935`（`python -m pyodide_llm` CLI）や `T944`（汎用 Tool Calling）を外部エージェント環境と疎結合に連携できるよう、標準 JSON-RPC ベースの MCP（stdio）入出力を Python で整備する。

#### T964.1 [低][Python] `pyodide-llm` ローカル MCP サーバ（stdio）実装 — 状態: **未着手**
##### T964.1.1 [低][Python] JSON-RPC 2.0 over stdio の軽量 MCP サーバ骨格（`python -m pyodide_llm.mcp`）を実装 — 状態: **未着手**
##### T964.1.2 [低][Python] `generate`・`translate`・`embed`・`decide` を MCP ツールとして登録・公開 — 状態: **未着手**
##### T964.1.3 [低][テスト] MCP `initialize` / `tools/list` / `tools/call` 往復の `pytest` 契約テストを追加 — 状態: **未着手**

#### T964.2 [低][Python] CLI 側からの外部 MCP ツールサーバ接続 — 状態: **未着手**
##### T964.2.1 [低][Python] 外部 MCP サーバへ接続しツール一覧を `T944`（Tool Calling）スキーマへ変換するクライアントを実装 — 状態: **未着手**
##### T964.2.2 [低][テスト] モック MCP サーバを用いた CLI 側ツール呼び出し往復 `pytest` を追加 — 状態: **未着手**
##### T964.2.3 [低][ドキュメント] MCP 連携設定例とセキュリティ境界（許可ツール明示）をドキュメント化 — 状態: **未着手**

### T965 [低][信頼性][サポート] プライバシー保護付き 1 クリック診断レポート（端末・WebGPU・OPFS・エラーログ JSON）書き出し — 状態: **未着手**
- 背景: 実機不具合報告（iPhone Safari・Android Chrome・Chromebook）時にユーザーが手作業でコンソールログやアダプタ上限を収集している。会話本文を一切含めない安全な診断 JSON を 1 クリックで出力できるようにする。

#### T965.1 [低][Python][ランタイム] 匿名化診断スキーマ定義とリングバッファ収集 — 状態: **未着手**
##### T965.1.1 [低][Python] 診断 JSON スキーマ（UA・COI・WASM・WebGPU limits・OPFS・モデル ID・直近エラー 50 件）を Python 正本で定義 — 状態: **未着手**
##### T965.1.2 [低][Python] プロンプト本文・HF トークン・ローカルパスを自動除外／マスクする匿名化フィルタを実装 — 状態: **未着手**
##### T965.1.3 [低][ランタイム] Worker／UI の非致命エラーと初期化タイムラインを軽量リングバッファへ記録 — 状態: **未着手**

#### T965.2 [低][UI][テスト] 1 クリックコピー／JSON ダウンロード UI と個人情報混入防止テスト — 状態: **未着手**
##### T965.2.1 [低][UI] 設定パネルおよびエラーバナーに「診断レポートをコピー／JSON 保存」ボタンを追加 — 状態: **未着手**
##### T965.2.2 [低][テスト] 出力 JSON にユーザー発話・HF トークン・ローカルパスが絶対に含まれないことを検証する回帰テストを追加 — 状態: **未着手**
##### T965.2.3 [低][テスト] エラー発生時リングバッファ採取→匿名化→JSON 出力の E2E 検証を追加 — 状態: **未着手**

### T966 [終盤][Python優先][設計] 全コードベース棚卸し・Python／WASM・WGSL・TS 境界明文化とドキュメント整合 — 状態: **未着手**
- 背景: 本リポジトリ（`pyodide-llm`）は「速度を少し犠牲にできる部分はすべて Python、真の計算ホットパス（WASM SIMD・WebGPU/WGSL・1 トークン実行ループ）と最小限のブラウザ／Worker／UI 接着のみ TypeScript」が基本方針（`AGENTS.md`）。後続の `T967`〜`T971` の基準となる分類と境界を最初に確定する。

#### T966.1 [終盤][監査] 全 TS ファイルのホットパス／非ホットパス分類と境界明文化 — 状態: **未着手**
##### T966.1.1 [終盤][監査] `src/`・`scripts/`・`tests/` の全 TS ファイルと `src/python/` の重複・速度影響一覧を作成 — 状態: **未着手**
##### T966.1.2 [終盤][設計] Python 正本領域と WASM/WGSL/最小 TS 領域の境界ルールを `AGENTS.md`・`docs/architecture.md` へ明文化 — 状態: **未着手**
##### T966.1.3 [終盤][テスト] 境界ルール違反（重複非ホットパス TS 新設）を検知する静的チェック仕様を策定 — 状態: **未着手**

#### T966.2 [終盤][Python][整合] `/decide/` ロジックの `decide.py` 正本化とドキュメント整合 — 状態: **未着手**
##### T966.2.1 [終盤][Python] `src/page/decide.tsx`（198 行）のプロンプト構築・結果パース・検証ロジックを `src/python/engine/decide.py` 正本へ移行 — 状態: **未着手**
##### T966.2.2 [終盤][整理] `src/page/decide.tsx` を描画専用コンポーネントへ縮退し `pytest`・UI 契約テストを通過確認 — 状態: **未着手**
##### T966.2.3 [終盤][ドキュメント] `README.md`・`docs/architecture.md`・`docs/performance.md`・`docs/webgpu.md` の「Pyodide-zero」前提表現を Python 優先方針へ整合更新 — 状態: **未着手**

### T967 [終盤][Python][変換・翻訳・トークナイザ] 変換・翻訳・文書処理・トークナイザの Python 正本一本化（約 3,258 行の重複 TS 削減） — 状態: **未着手**
- 背景: 変換・翻訳・文書処理・トークナイザは非ホットパスであり `src/python/` に正本が存在する。重複する TS 実装を撤去して単一ソースへ統一する。

#### T967.1 [終盤][Python] 変換器（`src/runtime/convert/` 1,224 行）の Python 正本一本化 — 状態: **未着手**
##### T967.1.1 [終盤][Python] `gguf-reader.ts`（426 行）を `src/python/convert/gguf.py` 正本へ一本化し重複 TS を撤去 — 状態: **未着手**
##### T967.1.2 [終盤][Python] `native-converter.ts`・`stream-writer.ts`（798 行）を `src/python/convert/stream.py`・`conduct.py` 正本へ一本化し重複 TS を撤去 — 状態: **未着手**
##### T967.1.3 [終盤][テスト] `native-converter-check.ts`・`gguf-reader-check.ts`・`stream-writer-check.ts` と `pytest` を Python 正本構成へ整合化 — 状態: **未着手**

#### T967.2 [終盤][Python] 翻訳・文書処理（`translate-native.ts` 785 行）の Python 正本一本化 — 状態: **未着手**
##### T967.2.1 [終盤][Python] `src/runtime/translate-native.ts`（785 行）の文書分割・再翻訳制御を `document.py`・`translating.py`・`pfml.py` 正本へ一本化 — 状態: **未着手**
##### T967.2.2 [終盤][整理] 重複 TS 実装 `translate-native.ts` を撤去し Worker 呼び出しを Python 正本へ統一 — 状態: **未着手**
##### T967.2.3 [終盤][テスト] `translate-native-check.ts` と翻訳 E2E・`pytest` を Python 正本構成へ整合化 — 状態: **未着手**

#### T967.3 [終盤][Python] トークナイザ群（`tokenizer-*.ts` 1,249 行）の Python 正本一本化 — 状態: **未着手**
##### T967.3.1 [終盤][Python] `tokenizer-bin.ts`・`tokenizer-bytebpe.ts`（638 行）を `src/python/engine/tokenizer.py` 正本へ一本化し重複 TS を撤去 — 状態: **未着手**
##### T967.3.2 [終盤][Python] `tokenizer-unigram.ts`（611 行）を `src/python/engine/tokenizer.py`・`tokenizer_sp.py` 正本へ一本化し重複 TS を撤去 — 状態: **未着手**
##### T967.3.3 [終盤][テスト] `bytebpe-tokenizer-check.ts`・`unigram-tokenizer-check.ts` と `pytest` を Python 正本構成へ整合化 — 状態: **未着手**

### T968 [終盤][Python][ランタイム] チェックポイント解析・起動制御・`forward/` プランニング＆純 JS フォールバック・`worker/` 制御の Python 正本化（約 6,584 行） — 状態: **未着手**
- 背景: モデルロード時に 1 回だけ走るチェックポイント解析・起動制御・メモリ見積り・GPU 適合判定・Worker 制御・新アーキテクチャ純 JS フォールバックを Python 正本へ寄せ、TS 側は 1 トークン実行ホットループと薄い I/O 接着のみへ縮退させる。

#### T968.1 [終盤][Python] チェックポイント解析・モデル起動制御・Jinja テンプレート（1,852 行）の Python 正本一本化 — 状態: **未着手**
##### T968.1.1 [終盤][Python] `checkpoint-dtype.ts`（213 行）・`checkpoint-layout.ts`（598 行）を `src/python/engine/`（`checkpoint.py`・`dtypes.py`・`layout.py`・`layouts.py`）正本へ統一 — 状態: **未着手**
##### T968.1.2 [終盤][Python] `native-llama.ts`・`native-core.ts`・`pyodide-optional.ts`・`jinja.ts`・`worker/native.ts`・`worker/template.ts`（1,041 行）を `model.py`・`generation.py`・`sampler.py`・`convert/template.py` 正本へ統一 — 状態: **未着手**
##### T968.1.3 [終盤][テスト] `native-*`・`pyodide-optional`・`jinja` 契約テストとブラウザ E2E を Python 正本構成へ更新 — 状態: **未着手**

#### T968.2 [終盤][Python] `src/runtime/forward/` ロード時プランニング・メモリ計算・GPU 適合判定（13 ファイル 1,724 行）の Python 正本化 — 状態: **未着手**
##### T968.2.1 [終盤][Python] メモリ見積り・アーキテクチャ定義・サイズ計算（`memory.ts`・`architectures.ts`・`sizes.ts`・`kinds.ts`・`perlayer.ts`）を `plan.py`・`layout.py`・`modelsetup.py` へ統合 — 状態: **未着手**
##### T968.2.2 [終盤][Python] GPU 適合判定・経路選択・スキップ理由生成（`gpufit.ts`・`aloneplan.ts`・`choice.ts`・`backend.ts`・`reasons.ts`・`paths.ts`・`pairs.ts`・`blocks.ts`）を Python 正本へ統合 — 状態: **未着手**
##### T968.2.3 [終盤][テスト] `tests/runtime/`・`plan-keys-check.ts`・`reasons-check.ts` を Python プラン正本構成へ整合化 — 状態: **未着手**

#### T968.3 [終盤][Python] `src/runtime/forward/` 新アーキテクチャ純 JS フォールバック群（1,008 行）の Python 正本統一 — 状態: **未着手**
##### T968.3.1 [終盤][Python] `ergo.ts`・`gated-residual.ts`・`ngram-ple.ts`・`sparse-attn.ts` の純 JS フォールバックを `ergo_ops.py`・`gated_residual.py`・`ngram_ple.py`・`sparse_attn.py` 正本へ統一 — 状態: **未着手**
##### T968.3.2 [終盤][Python] `expert-cache.ts`・`tensors.ts` のインデックス・レイアウト管理を `expert_index.py`・`tensors.py` へ寄せ TS 側は OPFS 読出と WASM/WebGPU 渡しのみへ簡素化 — 状態: **未着手**
##### T968.3.3 [終盤][テスト] `extensions-dispatch-check`・`expert-cache-tuning-check`・`opfs-moe-offload-check`・`tensors-check` を整合化 — 状態: **未着手**

#### T968.4 [終盤][Python][Worker] `src/runtime/worker/` の非ホットパス制御・オーケストレーション（約 2,000 行）の Python 側寄せ — 状態: **未着手**
##### T968.4.1 [終盤][Python] 変換進行・拡張メタ復元・重み配置判断（`convert.ts`・`conduct.ts`・`extensions.ts`・`alone.ts`・`weights.ts`）の判断ロジックを `src/python/` へ集約 — 状態: **未着手**
##### T968.4.2 [終盤][Python] `worker/vision.ts`（404 行）の `mmproj` メタ解析・前処理制御を `mmproj.py`・`video.py` へ寄せ Worker TS は fetch/Cache/WebGPU 接着のみへ縮退 — 状態: **未着手**
##### T968.4.3 [終盤][テスト] `tests/worker/`・`tests/worker-sink/` の契約テストを薄い Worker 接着構成へ更新 — 状態: **未着手**

### T969 [終盤][Python][WGSL・GPU] `src/runtime/shaders/` WGSL コード生成器（6,980 行）・`gpu/` 静的メタ表（541 行）・CPU 検算群（1,364 行）の Python 化 — 状態: **未着手**
- 背景: WGSL 文字列生成・静的パッキング表・ベンチマーク CPU リファレンス検算はいずれもロード時／ビルド時／検算時のみの非ホットパスであり、Python 化で `shaders.js`（279 kB）削減と単一正本化を両立できる。

#### T969.1 [終盤][Python][WGSL] `src/runtime/shaders/` WGSL コード生成器（27 ファイル 6,980 行）の Python 化 — 状態: **未着手**
##### T969.1.1 [終盤][Python] `src/runtime/shaders/*.ts` をビルド時 Python 生成（`.wgsl` / バンドル）と Pyodide ロード時 Python 生成に分類 — 状態: **未着手**
##### T969.1.2 [終盤][Python] 標準カーネル群（`matvec`・`attention`・`fused`・`prompt`・`sample` 等）の WGSL 生成器を Python 化し `shaders.js` を大幅削減 — 状態: **未着手**
##### T969.1.3 [終盤][Python] 拡張カーネル群（`moe`・`mxfp4`・`sparse-attn`・`vit`・`superblocks`・`stateful` 等）の WGSL 生成器を Python 化し `naga`・Dawn CI 一致を確認 — 状態: **未着手**

#### T969.2 [終盤][Python][GPU] `src/runtime/gpu/` のロード時静的メタ・ルーティング表（541 行）の Python 自動生成化 — 状態: **未着手**
##### T969.2.1 [終盤][Python] `weights-route.ts`・`packings.ts`・`kinds.ts`・`activations.ts` を `scripts/gen_schema.py` で Python 正本から自動生成 — 状態: **未着手**
##### T969.2.2 [終盤][Python] `gpu/requests.ts`・`timing.ts` の非ホットパスを整理し `gpu/` を純粋な WebGPU コマンド実行層へ集約 — 状態: **未着手**
##### T969.2.3 [終盤][テスト] `tests/gpu/`・`plan-keys-check.ts` で自動生成表の整合を検証 — 状態: **未着手**

#### T969.3 [終盤][Python][ベンチマーク] `src/runtime/benchmark/gpu/` の CPU リファレンス検算群（1,364 行）の Python 集約 — 状態: **未着手**
##### T969.3.1 [終盤][評価] `check.ts`・`layercheck.ts`・`generatecheck.ts`・`gpu/reference.ts`・`halves.ts` と `src/python/engine/` の重複を整理 — 状態: **未着手**
##### T969.3.2 [終盤][Python] 非ホットパスの CPU リファレンス検算を Python 正本へ集約し TS 側は GPU 実行結果の受け渡しのみへ簡素化 — 状態: **未着手**
##### T969.3.3 [終盤][テスト] `tests/bench/`・`tests/gpu-check/` を Python 検算正本へ整合化 — 状態: **未着手**

### T970 [終盤][Python][ビルド・スキーマ・カタログ] `scripts/` ツール 7 本（1,442 行）・契約スキーマ（1,340 行）・`src/models/`（1,572 行）・`benchmark/tables/`（2,098 行）の Python 統一 — 状態: **未着手**
- 背景: ビルド・検証スクリプト、Python/TS 間の契約型・スキーマ、カタログ生成、ベンチマーク表整形は完全に非ホットパスであり Python 単一正本化の効果が高い。

#### T970.1 [終盤][Python][ビルド] `scripts/` の非ホットパス TS ツール 7 本（1,442 行）の Python 統一 — 状態: **未着手**
##### T970.1.1 [終盤][Python] WGSL ツール 2 本（`build_wgsl.ts`・`validate_wgsl.ts`）を `scripts/build_wgsl.py`・`scripts/validate_wgsl.py` へ移行 — 状態: **未着手**
##### T970.1.2 [終盤][Python] カタログツール 5 本（`build_catalog_split.ts`・`verify_catalog.ts`・`check_hf_links.ts`・`update_catalog_entry.ts`・`export_catalog.ts`）を Python へ移行 — 状態: **未着手**
##### T970.1.3 [終盤][CI] `package.json`・`Makefile`・`.github/workflows/` の呼び出し先を Python スクリプトへ切替え旧 `.ts` を削除 — 状態: **未着手**

#### T970.2 [終盤][Python][スキーマ] `src/runtime/contracts/`（1,121 行）・`schemas.ts`（219 行）の Python 単一正本自動生成化 — 状態: **未着手**
##### T970.2.1 [終盤][Python] `scripts/gen_schema.py` を拡張し `contracts/form.ts`・`plan.ts`・`conduct.ts`・`messages.ts`・`gpu/protocol.ts` を Python 正本から自動生成 — 状態: **未着手**
##### T970.2.2 [終盤][Python] `src/runtime/schemas.ts`（Valibot）を Python スキーマ正本から自動生成し手書き二重管理を解消 — 状態: **未着手**
##### T970.2.3 [終盤][CI] `scripts/gen_schema.py --check` で全契約型・スキーマのドリフト 0 を CI 常時保証 — 状態: **未着手**

#### T970.3 [終盤][Python][カタログ] `src/models/`（1,572 行）と `src/benchmark/tables/`（2,098 行）の Python 移行 — 状態: **未着手**
##### T970.3.1 [終盤][Python] `src/models/` のカタログ・メタデータ・メモリ計算生成を Python ビルド時生成へ移行しブラウザ側は静的 JSON 読込＋薄い型定義へ縮小 — 状態: **未着手**
##### T970.3.2 [終盤][評価] `src/benchmark/tables/`（22 ファイル 2,098 行）の Pyodide Python 側移行に伴う `/benchmark/` 起動コストとメリットを検証し採否を確定 — 状態: **未着手**
##### T970.3.3 [終盤][Python] 採択範囲の移行と `tests/bench/`・`models-check.ts`・`picker-meta-check.ts` の整合化 — 状態: **未着手**

### T971 [終盤][Python][テスト・整理] 静的検査（`checks/`・`contracts/`）・シェルスクリプト 41 本・`page/` 非 DOM・モノレポ骨格の Python 統一と整理 — 状態: **未着手**
- 背景: 非ブラウザ静的検査・テスト用 `.sh` ハーネス・UI 非 DOM 純粋ロジック・モノレポ TS スタブを Python 中心構成へ整理し保守コストを下げる。

#### T971.1 [終盤][Python][テスト] `tests/checks/`（2,846 行）・`tests/contracts/`（10,757 行）の静的検査の `pytest` 統合 — 状態: **未着手**
##### T971.1.1 [終盤][テスト] `tests/checks/` のファイル・YAML・ドキュメント・台帳検査（`workflows-check`・`docs-check`・`dist-check` 等）を `pytest` へ移行 — 状態: **未着手**
##### T971.1.2 [終盤][テスト] `tests/contracts/` の非ブラウザ・非 JS 固有の契約検査（`task-ledger-check`・`catalog-check`・`models-check`・`hf-links-check` 等）を `pytest` へ移行 — 状態: **未着手**
##### T971.1.3 [終盤][CI] `package.json` の `contracts` と `tests.yml` を Python 静的検査＋最小 TS/ブラウザ検査構成へ整理 — 状態: **未着手**

#### T971.2 [終盤][Python][整理] `src/page/` 非 DOM ロジック（約 814 行）と `tests/**/*.sh` ハーネス（41 本 3,086 行）の Python 統一 — 状態: **未着手**
##### T971.2.1 [終盤][評価] `src/page/` の非 DOM 純粋ロジック（`repository.ts`・`translating.ts`・`lines.ts`・`parameters.ts`・`address.ts`・`fields.ts`・`thought.ts`・`recovery.ts`・`remaining.ts`）の Python 移行範囲を判定 — 状態: **未着手**
##### T971.2.2 [終盤][Python] `tests/browser/*.sh`・`page/*.sh`・`reference/*.sh`・`scripts/*.sh`・`suite/*.sh`（41 本）を Python（`pytest` / `tests/lib/`）へ段階統合 — 状態: **未着手**
##### T971.2.3 [終盤][CI] `.github/workflows/`・`Makefile` から旧シェルスクリプト呼び出しを整理し Python ランナーへ統一 — 状態: **未着手**

#### T971.3 [終盤][整理][構成] `apps/`・`packages/` モノレポ骨格と実験プロトタイプ（`webnn.ts` 等）の整理 — 状態: **未着手**
##### T971.3.1 [終盤][監査] `apps/web/`・`packages/{contracts,kernels,models,runtime,python}/` の実参照有無を調査し不要 TS スタブを整理 — 状態: **未着手**
##### T971.3.2 [終盤][整理] `src/runtime/webnn.ts`（72 行）等の未使用実験プロトタイプの存廃・配置を整理し `webnn-check.ts` と整合化 — 状態: **未着手**
##### T971.3.3 [終盤][ドキュメント] `README.md`・`docs/architecture.md` のディレクトリ構成図を整理後の Python 中心構成へ更新 — 状態: **未着手**

### T972 [終盤][Python][ベンチマーク] ベンチマーク実行計画・セクション制御・結果集計（`src/runtime/benchmark/` 非 GPU 実行部約 4,032 行・`src/benchmark/` 979 行）の Python 正本化 — 状態: **未着手**
- 背景: `T969.3`（GPU CPU 検算 1,364 行）・`T970.3.2`（`benchmark/tables/` 2,098 行）の外側に残る `src/runtime/benchmark/`（`sections.ts` 605 行・`nextgen.ts` 595 行・`device.ts` 492 行・`layerparts.ts` 430 行等）および `src/benchmark/`（`section.ts`・`run.ts`・`page-memory.ts`・`model.ts` 等 979 行）の非ホットパス制御・集計ロジックを Python へ集約する。

#### T972.1 [終盤][Python] `src/runtime/benchmark/` のセクション計画・端末能力分類・結果集計の Python 化 — 状態: **未着手**
##### T972.1.1 [終盤][Python] `sections.ts`・`device.ts`・`layerparts.ts`・`nextgen.ts` から計画生成・端末属性分類を `src/python/benchmark/` へ移行 — 状態: **未着手**
##### T972.1.2 [終盤][Python] 計測結果集計・速度比算出・合否判定ロジックを `src/python/benchmark/` へ集約 — 状態: **未着手**
##### T972.1.3 [終盤][整理] TS 側 `src/runtime/benchmark/` を WASM/WebGPU 純粋計測ループと生時間（ms）返却のみへ縮退 — 状態: **未着手**

#### T972.2 [終盤][Python] `src/benchmark/` ページ制御・実行オプション解析の Python 集約 — 状態: **未着手**
##### T972.2.1 [終盤][Python] `run.ts`・`section.ts`・`model.ts`・`page-memory.ts` の URL パラメータ解釈・実行スケジュールを Python へ移行 — 状態: **未着手**
##### T972.2.2 [終盤][Python] メモリ集計と進捗状態計算を Python 正本へ移行 — 状態: **未着手**
##### T972.2.3 [終盤][テスト] `/benchmark/?run=quick`・`standard`・`full` の出力 JSON 一致と E2E 通過を検証 — 状態: **未着手**

### T973 [終盤][Python][ストレージ] OPFS/Cache メタ管理・配置戦略・ソース解決・エラー分類（`src/runtime/kept/` 666 行・`worker/sources.ts` 342 行・`failure.ts` 等）の Python 正本化 — 状態: **未着手**
- 背景: `src/runtime/kept/`（`opfs.ts` 530 行・`cache.ts` 85 行・`place.ts` 51 行）・`worker/sources.ts`（342 行）・`failure.ts`・`updated.ts` に含まれるキャッシュ鍵設計・バージョン失効・配置計画・HF Range URL 解決・エラー分類はすべて非ホットパスであり Python 正本化できる。

#### T973.1 [終盤][Python] OPFS / CacheStorage メタデータ・配置・失効判定の Python 化 — 状態: **未着手**
##### T973.1.1 [終盤][Python] OPFS マニフェスト索引・キャッシュ鍵・容量配分ロジックを `src/python/engine/storage_plan.py` へ集約 — 状態: **未着手**
##### T973.1.2 [終盤][Python] バージョン失効・GC 候補選定ロジックを Python 正本へ集約 — 状態: **未着手**
##### T973.1.3 [終盤][整理] `src/runtime/kept/*.ts` を OPFS / CacheStorage ブラウザハンドル I/O のみの薄いグルーへ縮小 — 状態: **未着手**

#### T973.2 [終盤][Python] ソース URL 解決・エラー分類（`worker/sources.ts`・`failure.ts`・`updated.ts`）の Python 化 — 状態: **未着手**
##### T973.2.1 [終盤][Python] `worker/sources.ts` の HF リポジトリ解決・ファイルリスト生成を Python 正本へ移行 — 状態: **未着手**
##### T973.2.2 [終盤][Python] `failure.ts`・`updated.ts` の HTTP エラー／OOM 原因分類メッセージを Python 正本へ移行 — 状態: **未着手**
##### T973.2.3 [終盤][テスト] `kept-check`・`updated-check`・`sources` 契約テストを Python 構成へ整合化 — 状態: **未着手**

### T974 [終盤][Python][テスト] ベンチマーク・評価テストハーネス（`tests/bench/` 36 本 5,368 行・`tests/eval/` TS/SH 183 行）の `pytest` 統一 — 状態: **未着手**
- 背景: `tests/bench/`（36 ファイル 5,368 行）と `tests/eval/`（`perplexity.ts`・`document_measure.ts`・`wllama_*.sh` 計 183 行）は実行オーケストレーション・数値比較・表フォーマット検証が中心であり、Python（`pytest`）へ統一することで評価基盤を一本化できる。

#### T974.1 [終盤][Python] `tests/bench/`（36 本 5,368 行）の段階的 `pytest` 移行 — 状態: **未着手**
##### T974.1.1 [終盤][Python] `tests/bench/` のテーブル整形・デバイス計画・`gpuplan` 検証系を `pytest` へ移行 — 状態: **未着手**
##### T974.1.2 [終盤][Python] カーネル計測ラッパ（`saluki-kernel-bench`・`ternary-bench`・`sample-bench` 等）の集計・判定を Python へ移行 — 状態: **未着手**
##### T974.1.3 [終盤][整理] 移行済み TS ベンチテストを削除し `pytest` での全件通過を確認 — 状態: **未着手**

#### T974.2 [終盤][Python] `tests/eval/` 残余 TS/SH の Python 一本化 — 状態: **未着手**
##### T974.2.1 [終盤][Python] `perplexity.ts`・`document_measure.ts` を Python 評価モジュールへ統合 — 状態: **未着手**
##### T974.2.2 [終盤][Python] `wllama_native.sh`・`wllama_flags.sh` を Python ラッパへ置換 — 状態: **未着手**
##### T974.2.3 [終盤][CI] 移行完了した旧 TS/SH を削除し `Makefile`・CI ワークフローを `pytest` 呼び出しへ切替 — 状態: **未着手**

### T975 [終盤][Python][E2E] ブラウザ E2E・GPU 検算ハーネス・共通テストライブラリ（`tests/browser/`・`tests/page/`・`tests/gpu-check/`・`tests/lib/` 計 66 本 9,497 行）の Python 移行 — 状態: **未着手**
- 背景: Playwright Python（`pytest-playwright`）を活用すれば、`tests/browser/`（2,902 行）・`tests/page/`（2,107 行）・`tests/gpu-check/`（2,517 行）・`tests/lib/`（1,971 行）の計 9,497 行を Python テスト基盤へ統一できる。

#### T975.1 [終盤][Python] `tests/lib/`（27 本 1,971 行）と `tests/gpu-check/`（11 本 2,517 行）の Python 統一 — 状態: **未着手**
##### T975.1.1 [終盤][Python] `tests/lib/` の静的サーバ・スクリーンショット・待機・進行監視ヘルパを `tests/lib/*.py` へ統合 — 状態: **未着手**
##### T975.1.2 [終盤][Python] `tests/gpu-check/` の参照モデル・合否判定（`reference.ts`・`verdicts.ts`・`models.ts`）を Python へ移行 — 状態: **未着手**
##### T975.1.3 [終盤][テスト] 移行した Python ヘルパ・検算ロジックの単体テスト通過と重複 TS 削除を確認 — 状態: **未着手**

#### T975.2 [終盤][Python] `tests/browser/`（17 本 2,902 行）と `tests/page/`（11 本 2,107 行）の Playwright Python 化 — 状態: **未着手**
##### T975.2.1 [終盤][Python] `tests/browser/`（`e2e.ts`・`updated-in-browser.ts` 等 17 本）を `pytest` + Playwright Python へ段階移行 — 状態: **未着手**
##### T975.2.2 [終盤][Python] `tests/page/`（`page-27b*.ts` 等 11 本）を Playwright Python へ移行 — 状態: **未着手**
##### T975.2.3 [終盤][CI] ブラウザ E2E ワークフローを Python ランナーへ切替え旧 TS/SH テストを削除 — 状態: **未着手**

### T976 [終盤][Python][テスト] ランタイム・GPU・Worker・Fakes テスト群（`tests/runtime/`・`tests/gpu/`・`tests/worker/`・`tests/fakes/`・`tests/unchanged/` 等 116 本約 22,746 行）の `pytest` 移行 — 状態: **未着手**
- 背景: `T967`〜`T973` でランタイム・Worker・GPU 計画の正本が Python へ移るのに伴い、対応する 22,746 行の TS テスト・フェイク群も `pytest` へ移行し、TS 側は最小限のブラウザグルー試験のみ残す。

#### T976.1 [終盤][Python] `tests/fakes/`（1,094 行）・`tests/runtime/`（7,257 行）・`tests/worker/`（4,005 行）・`tests/worker-sink/`（925 行）の `pytest` 化 — 状態: **未着手**
##### T976.1.1 [終盤][Python] `tests/fakes/`（`gpu-answers`・`gpu-model`・`gpu-plans`・`webgpu`）のフェイク定義を Python フィクスチャへ移行 — 状態: **未着手**
##### T976.1.2 [終盤][Python] `tests/runtime/`・`tests/worker/`・`tests/worker-sink/` のうち Python 化済みロジック検証を `pytest` へ移行 — 状態: **未着手**
##### T976.1.3 [終盤][整理] 移行完了した重複 TS テストを削除し `pytest` 全通過を確認 — 状態: **未着手**

#### T976.2 [終盤][Python] `tests/gpu/`（5,094 行）・`tests/gpu-part/`・`tests/gpu-worker-parts/`・`tests/gpu-default/`・`tests/unchanged/`・`tests/page-parts/`（計 4,371 行）の整理と `pytest` 化 — 状態: **未着手**
##### T976.2.1 [終盤][Python] 適合判定・選択・トークン計画（`tests/gpu/`・`gpu-part/`・`gpu-default/`）を `pytest` へ移行 — 状態: **未着手**
##### T976.2.2 [終盤][Python] 回帰不変（`tests/unchanged/`）・ページ部分試験（`tests/page-parts/`）を `pytest` へ移行 — 状態: **未着手**
##### T976.2.3 [終盤][テスト] WebGPU コマンドエンコード直結の最小 TS テストのみ残し、テスト実行時間と重複を削減 — 状態: **未着手**

### T977 [終盤][Python][テスト] スモーク・カーネル参照検証・ツリー検査（`tests/smoke/`・`tests/kernels/`・`tests/kernels-browser/`・`tests/tree.ts` 計 33 本約 7,951 行）の Python 参照正本化 — 状態: **未着手**
- 背景: `tests/tree.ts`（168 行）は `tests/tree.py` と重複しており、`tests/kernels/`（5,194 行）・`tests/smoke/`（1,433 行）の参照計算・期待値生成も Python 正本と重複している。

#### T977.1 [終盤][Python] `tests/tree.ts`・`tests/types.ts`・`tests/smoke/` の Python 統一 — 状態: **未着手**
##### T977.1.1 [終盤][Python] `tests/tree.ts` を `tests/tree.py` へ一本化し重複ツリー検査コードを削除 — 状態: **未着手**
##### T977.1.2 [終盤][Python] `tests/smoke/`（`core.ts`・`options.ts`・`kernels.ts` 1,433 行）の期待値・シナリオ検証を Python スモークテストへ移行 — 状態: **未着手**
##### T977.1.3 [終盤][テスト] 移行後のスモーク・ツリー検査が CI で完全再現することを確認 — 状態: **未着手**

#### T977.2 [終盤][Python] `tests/kernels/`（5,194 行）・`tests/kernels-browser/`（1,003 行）の参照計算 Python 正本化 — 状態: **未着手**
##### T977.2.1 [終盤][Python] `ternary-forms.ts`・`nextgen-gpu-check.ts` 等の参照数学・テストベクタ生成を Python（NumPy）へ集約 — 状態: **未着手**
##### T977.2.2 [終盤][整理] WASM バイナリ実行のみ薄いランナーへ分離し重複 TS 参照計算を削除 — 状態: **未着手**
##### T977.2.3 [終盤][テスト] 数値照合とレポートを `pytest` で完結させ全カーネル通過を確認 — 状態: **未着手**

### T978 [終盤][Python][UI] UI 状態・ピッカー検索フィルタ・ストリーム状態還元・Markdown 前処理（`src/page/` 残余非描画ロジック約 1,426 行）の Python 正本化 — 状態: **未着手**
- 背景: `T971.2.1`（9 本約 814 行）の外側に残る `ModelPickerFilters.tsx`（264 行）・`picker-state.ts`（86 行）・`choose.ts`（218 行）・`list.ts`（216 行）・`receiver.ts`（291 行）・`remembered.ts`（110 行）・`markdown-enhance.ts`（167 行）・`markdown.ts`（74 行）の非 DOM 状態計算を Python へ寄せ、Preact 側を純粋描画層とする。

#### T978.1 [終盤][Python] モデルピッカー検索・フィルタ・互換スコア計算の Python 化 — 状態: **未着手**
##### T978.1.1 [終盤][Python] 237 モデルの検索・絞り込み・ソート・互換判定ロジックを `src/python/ui/picker.py` へ移行 — 状態: **未着手**
##### T978.1.2 [終盤][整理] `ModelPicker.tsx`・`ModelPickerFilters.tsx`・`choose.ts`・`list.ts` を Python 計算結果の描画のみへ簡素化 — 状態: **未着手**
##### T978.1.3 [終盤][テスト] フィルタ条件組合せ・検索速度・ピッカー UI 契約テストの通過を確認 — 状態: **未着手**

#### T978.2 [終盤][Python] ストリームイベント還元・Markdown/数式前処理の Python 化 — 状態: **未着手**
##### T978.2.1 [終盤][Python] `receiver.ts`・`remembered.ts` のストリームメッセージ状態還元を Python へ移行 — 状態: **未着手**
##### T978.2.2 [終盤][Python] `markdown.ts`・`markdown-enhance.ts` のコードブロック／数式前処理を Python へ移行 — 状態: **未着手**
##### T978.2.3 [終盤][テスト] `pytest` で状態遷移・Markdown 前処理・XSS 境界の単体テストを網羅 — 状態: **未着手**

### T979 [終盤][Python][WebGPU] `src/runtime/gpu/` ロード時バッファ配置・Vision パッチ計画・アダプタ能力判定（非実行部約 1,410 行）の Python 計画正本化 — 状態: **未着手**
- 背景: `T969.2`（静的メタ表 541 行）の外側に残る `gpu/weights.ts`（496 行）・`gpu/vision.ts`（557 行）・`gpu/device.ts`（357 行）のうち、ロード時や画像 1 枚ごとに行うバッファオフセット計算・パッチ分割計画・アダプタ上限判定はホットパスではなく Python 正本で決定論的に計算できる。

#### T979.1 [終盤][Python] GPU 重みバッファレイアウトとアダプタ能力判定の Python 化 — 状態: **未着手**
##### T979.1.1 [終盤][Python] `gpu/weights.ts` のバッファ分割・256B アラインメント・オフセット表生成を Python へ移行 — 状態: **未着手**
##### T979.1.2 [終盤][Python] `gpu/device.ts` のアダプタ能力・上限分類ロジックを Python へ移行 — 状態: **未着手**
##### T979.1.3 [終盤][整理] TS 側 `gpu/weights.ts`・`gpu/device.ts` を Python 計画表に従う `createBuffer` / `writeBuffer` 実行のみへ縮退 — 状態: **未着手**

#### T979.2 [終盤][Python] `gpu/vision.ts` の Vision パッチ計画・タイル配置計算の Python 化 — 状態: **未着手**
##### T979.2.1 [終盤][Python] `gpu/vision.ts` の画像グリッド分割・パッチ位置埋め込み計画を `src/python/engine/mmproj.py` へ集約 — 状態: **未着手**
##### T979.2.2 [終盤][整理] TS 側 `gpu/vision.ts` を計画表に基づくテクスチャ／バッファ転送とシェーダ起動のみへ簡素化 — 状態: **未着手**
##### T979.2.3 [終盤][テスト] Dawn CI および `pytest` で GPU 計画表と出力ロジットの完全一致を確認 — 状態: **未着手**

### T980 [終盤][Python][ビルド] ビルド前処理・資産マニフェスト・タスクランナー（`vite.config.ts` 170 行内生成部・`Makefile`・`package.json`）の Python 統合オーケストレータ化 — 状態: **未着手**
- 背景: `vite.config.ts` 内に散在するコード生成・モデル／トークナイザ一覧解決と、`Makefile`・`package.json` に分散したビルド／検査コマンドを単一の Python タスクランナー（`scripts/build_all.py`）へ集約し、Vite は純粋な JS/CSS バンドルのみに徹する。

#### T980.1 [終盤][Python] `vite.config.ts` 前処理ロジックの Python 抽出 — 状態: **未着手**
##### T980.1.1 [終盤][Python] `python_archive`・カタログ分割・WGSL バンドル・資産マニフェスト生成を `scripts/build_assets.py` へ統合 — 状態: **未着手**
##### T980.1.2 [終盤][整理] `vite.config.ts` から `./src/models.ts`・`./src/page/folder.ts` 直接参照を排し Python 生成マニフェスト読込へ切替 — 状態: **未着手**
##### T980.1.3 [終盤][テスト] 開発サーバのファイル監視リビルドと本番ビルド生成物の完全一致を確認 — 状態: **未着手**

#### T980.2 [終盤][Python][CI] 開発・検証タスクランナーの Python 統一 — 状態: **未着手**
##### T980.2.1 [終盤][Python] `codegen`・`lint`・`types`・`contracts`・`build` を一括／部分実行できる Python CLI（`scripts/dev.py`）を整備 — 状態: **未着手**
##### T980.2.2 [終盤][整理] `Makefile`・`package.json` スクリプトを `scripts/dev.py` 呼び出しへ簡素化 — 状態: **未着手**
##### T980.2.3 [終盤][テスト] `npm run build`・`dist-check`・全 CI ワークフローでの再現性を検証 — 状態: **未着手**

### T981 [終盤][Python][Worker] ダウンロードジョブ計画・Range 分割・Worker ロード状態機械・計測集計（`jobs.ts` 525 行・`worker/` 残余 8 本約 900 行）の Python 正本化 — 状態: **未着手**
- 背景: `src/runtime/jobs.ts`（525 行）のチャンク分割・再試行・進捗計算、および `src/runtime/worker/` の残余非ホットパス群（`load.ts` 240 行・`ranges.ts` 198 行・`timing.ts` 149 行・`translate.ts` 101 行・`request.ts` 74 行・`loaded.ts` 51 行・`head.ts` 45 行・`outdated.ts` 42 行）はすべてロード／通信制御であり、Python 正本へ集約できる。

#### T981.1 [終盤][Python] `src/runtime/jobs.ts`（525 行）・`worker/ranges.ts`（198 行）のダウンロード計画 Python 化 — 状態: **未着手**
##### T981.1.1 [終盤][Python] `jobs.ts`・`ranges.ts` の Range チャンク分割・並列度決定・リトライバックオフを `src/python/engine/download_plan.py` へ移行 — 状態: **未着手**
##### T981.1.2 [終盤][整理] TS 側 `jobs.ts`・`ranges.ts` を `fetch` 実行とストリーム転送のみの薄いランナーへ縮小 — 状態: **未着手**
##### T981.1.3 [終盤][テスト] 途中中断・Range 再試行・並列進捗集計の `pytest` 単体テストを追加 — 状態: **未着手**

#### T981.2 [終盤][Python] Worker ロード状態機械・計測・鮮度判定（`load.ts`・`timing.ts`・`translate.ts`・`request.ts`・`loaded.ts`・`head.ts`・`outdated.ts`）の Python 化 — 状態: **未着手**
##### T981.2.1 [終盤][Python] `load.ts`・`loaded.ts`・`request.ts`・`translate.ts` のモデルロード状態機械を Python 正本へ集約 — 状態: **未着手**
##### T981.2.2 [終盤][Python] `head.ts`・`outdated.ts` のキャッシュ鮮度判定と `timing.ts` の区間計測集計を Python 正本へ集約 — 状態: **未着手**
##### T981.2.3 [終盤][テスト] `worker-check`・`worker-memory-check` を Python 状態機械正本構成へ整合化 — 状態: **未着手**

### T982 [終盤][Python][WebGPU] WebGPU パイプライン形態選定・バインド構成記述・起動グラフ組立（`gpu/{forms,tokenforms,start,block-cache,extensions}.ts` 計 1,117 行）の Python 計画正本化 — 状態: **未着手**
- 背景: `src/runtime/gpu/` のうち `forms.ts`（335 行）・`tokenforms.ts`（340 行）・`extensions.ts`（168 行）・`start.ts`（147 行）・`block-cache.ts`（127 行）はモデル起動時にパイプライン種別とバインド構成を決める非ホットパス処理であり、Python で決定論的な実行計画 JSON を生成する形へ寄せられる。

#### T982.1 [終盤][Python] `gpu/forms.ts`・`tokenforms.ts`・`extensions.ts` のパイプライン選定 Python 化 — 状態: **未着手**
##### T982.1.1 [終盤][Python] 層種別・量子化形式・拡張機能に応じた WebGPU パイプライン形態・ワークグループ寸法選定を Python 計画器へ移行 — 状態: **未着手**
##### T982.1.2 [終盤][整理] TS 側 `forms.ts`・`tokenforms.ts`・`extensions.ts` を Python 記述表からの `createComputePipelineAsync` 発行のみへ縮退 — 状態: **未着手**
##### T982.1.3 [終盤][テスト] 全 25 モデル家族×量子化形式でのパイプライン選定一致を `pytest` で検証 — 状態: **未着手**

#### T982.2 [終盤][Python] `gpu/start.ts`・`block-cache.ts` の起動計画とキャッシュ鍵管理の Python 化 — 状態: **未着手**
##### T982.2.1 [終盤][Python] `gpu/start.ts`・`block-cache.ts` の初期化順序・ブロックキャッシュ鍵設計を Python 正本へ集約 — 状態: **未着手**
##### T982.2.2 [終盤][整理] TS 側の重複起動判定ロジックを削除し薄い初期化ランナーへ縮退 — 状態: **未着手**
##### T982.2.3 [終盤][テスト] Dawn CI・`tests/gpu/` でパイプライン選定結果と推論出力の一致を検証 — 状態: **未着手**

### T983 [終盤][Python][ランタイム] `src/runtime/forward/` 残余セットアップ・KV/ステージング計画・型定義（`forward/{alone,cache,gpusidehelpers,engine-types,staging,control}.ts` 計 877 行）の Python 正本化 — 状態: **未着手**
- 背景: `T968.2`・`T968.3` の外側に残る `forward/` のロード時セットアップ（`alone.ts` 389 行・`cache.ts` 169 行・`gpusidehelpers.ts` 115 行・`engine-types.ts` 102 行・`staging.ts` 61 行・`control.ts` 41 行）のうち、オフセット計算・制御ビットレイアウト・型定義を Python 正本＋自動生成へ統一する。

#### T983.1 [終盤][Python] KV/ステージング配置計算と制御ビット定義の Python 化 — 状態: **未着手**
##### T983.1.1 [終盤][Python] `cache.ts`・`staging.ts`・`control.ts` のバッファオフセット・制御フラグ定義を `src/python/engine/plan.py` へ統合 — 状態: **未着手**
##### T983.1.2 [終盤][Python] `engine-types.ts` を `scripts/gen_schema.py` による Python 正本からの自動生成へ移行 — 状態: **未着手**
##### T983.1.3 [終盤][テスト] 生成型定義の `--check` 検証とオフセット整合 `pytest` を追加 — 状態: **未着手**

#### T983.2 [終盤][Python] `alone.ts`・`gpusidehelpers.ts` のロード時計画分離 — 状態: **未着手**
##### T983.2.1 [終盤][Python] `alone.ts`・`gpusidehelpers.ts` の GPU 単独配置初期化パラメータ計算を Python 計画器へ移行 — 状態: **未着手**
##### T983.2.2 [終盤][整理] TS 側 `alone.ts`・`gpusidehelpers.ts` を実行ループ呼び出しのみへ簡素化 — 状態: **未着手**
##### T983.2.3 [終盤][テスト] `tests/gpu-part/`・`tests/runtime/` で初期化計画と推論結果の一致を検証 — 状態: **未着手**

### T984 [終盤][Python][WASM] `kernels/` メタ定義生成（`blocks/types.ts` 378 行の Python 自動生成化）と `wasm64` 変換の `kernels/build.py` 集約検証 — 状態: **未着手**
- 背景: WASM SIMD 計算本体（AssemblyScript）はホットパスとして残すが、`kernels/blocks/types.ts`（378 行）のブロック定数・型定義や `kernels/wasm64.ts` の後段パッチ処理はビルド時生成であり、Python（`scripts/gen_schema.py`・`kernels/build.py`）へ集約可能か検証・統合する。

#### T984.1 [終盤][Python] `kernels/blocks/types.ts` の `schema/packings.json` Python 自動生成化 — 状態: **未着手**
##### T984.1.1 [終盤][Python] `scripts/gen_schema.py` を拡張しスーパーブロック／IQ の定数・オフセット定義を `schema/packings.json` から自動生成 — 状態: **未着手**
##### T984.1.2 [終盤][整理] 手書き `kernels/blocks/types.ts` を自動生成出力へ切替えドリフト防止チェックを追加 — 状態: **未着手**
##### T984.1.3 [終盤][テスト] 自動生成前後でコンパイル済み `.wasm` のバイナリ一致・全カーネルテスト通過を確認 — 状態: **未着手**

#### T984.2 [終盤][Python] `kernels/wasm64.ts` 後段パッチの `kernels/build.py` 集約可否検証 — 状態: **未着手**
##### T984.2.1 [終盤][評価] `afterCompile` の 64-bit メモリ宣言書換を `kernels/build.py` 内の純 Python WASM セクション書換へ寄せられるか検証 — 状態: **未着手**
##### T984.2.2 [終盤][Python] 可能な 64-bit メモリ宣言書換を `kernels/build.py` へ統合 — 状態: **未着手**
##### T984.2.3 [終盤][テスト] `wasm64` 回帰テスト（`T947`）で変換前後バイナリと実行結果の一致を確認 — 状態: **未着手**

### T985 [終盤][Python][UI] `src/page/` 末尾非 DOM 設定・モデル解決・入力整形ヘルパ（8 本計 600 行）の Python 正本化 — 状態: **未着手**
- 背景: `T971.2.1`・`T978` の外側に残る `settings.ts`（136 行）・`model.ts`（113 行）・`composer.ts`（91 行）・`folder.ts`（75 行）・`answer.ts`（60 行）・`target.ts`（55 行）・`choosing.ts`（43 行）・`shiki-langs.ts`（27 行）の非 DOM ルール（設定既定値・モデル解決・プロンプト整形・言語エイリアス表）を Python 正本へ集約する。

#### T985.1 [終盤][Python] 設定既定値・モデル解決・プロンプト整形ルールの Python 集約 — 状態: **未着手**
##### T985.1.1 [終盤][Python] `settings.ts`・`model.ts`・`target.ts`・`choosing.ts`・`folder.ts` の解決・検証ルールを `src/python/ui/config.py` へ移行 — 状態: **未着手**
##### T985.1.2 [終盤][Python] `composer.ts`・`answer.ts` のプロンプト整形・応答整形ルールを Python 正本へ移行 — 状態: **未着手**
##### T985.1.3 [終盤][Python] `shiki-langs.ts` の言語エイリアス定義を Python 正本へ移行 — 状態: **未着手**

#### T985.2 [終盤][テスト] 最小 DOM 接着化と `pytest`・UI 回帰検証 — 状態: **未着手**
##### T985.2.1 [終盤][整理] 上記 8 ファイルを DOM イベント配線のみの極薄グルーへ整理 — 状態: **未着手**
##### T985.2.2 [終盤][テスト] `pytest` で設定既定値・モデル解決・プロンプト整形の境界テストを追加 — 状態: **未着手**
##### T985.2.3 [終盤][テスト] ブラウザ E2E で設定復元・モデル切替・コードハイライトの回帰ゼロを確認 — 状態: **未着手**

### T986 [終盤][Python][依存整理] Python 正本化に伴う不要 npm 依存撤去（`@huggingface/jinja`・`fflate`・`valibot`・旧 TS テスト依存）とバンドル軽量化 — 状態: **未着手**
- 背景: `fflate`（`native-core.ts` 8 箇所）・`@huggingface/jinja`（`jinja.ts` 4 箇所）・`valibot`（3 箇所）は旧 TS 重複経路やスキーマ検証のためだけに導入されており、Python 標準ライブラリ（`zipfile`）および Python 正本（`template.py`・契約検証）への一本化完了後に丸ごと撤去できる。

#### T986.1 [終盤][Python] ランタイム npm 依存（`@huggingface/jinja`・`fflate`・`valibot`）の撤去 — 状態: **未着手**
##### T986.1.1 [終盤][整理] `T966`・`T968`・`T970` 完了後に `@huggingface/jinja`・`fflate` を `package.json` から削除し Python 正本（`template.py`・`zipfile`）へ完全切替 — 状態: **未着手**
##### T986.1.2 [終盤][整理] `valibot` を `package.json` から削除し Python スキーマ検証へ完全切替 — 状態: **未着手**
##### T986.1.3 [終盤][計測] 撤去前後の `dist/` バンドルサイズ削減量と初回ロード時間を計測・記録 — 状態: **未着手**

#### T986.2 [終盤][整理] 開発用 npm 依存（`@babel/parser`・`amaro`・`selenium-webdriver`・`vitest` 等）の棚卸しと削減 — 状態: **未着手**
##### T986.2.1 [終盤][整理] `T974`〜`T977` 完了後に不要となった `@babel/parser`・`amaro`・`selenium-webdriver`・`vitest` を `devDependencies` から削除 — 状態: **未着手**
##### T986.2.2 [終盤][整理] `package-lock.json` を再生成し `npm audit` 警告とインストール所要時間削減を確認 — 状態: **未着手**
##### T986.2.3 [終盤][テスト] 依存削減後の `npm ci`・`npm run build`・全 `pytest`・CI 通過を確認 — 状態: **未着手**

### T987 [終盤][Python][CI] `.github/workflows/` 14 本（2,029 行）内のインライン Bash / Node スクリプトの Python CI ヘルパ（`scripts/ci/`）抽出・統一 — 状態: **未着手**
- 背景: 14 本の GitHub Actions ワークフロー（`browsers.yml` 405 行・`gpu-prompt.yml` 304 行・`tests.yml` 167 行・`models.yml` 154 行等、計 2,029 行）に 61 箇所の `node`/`npx` 呼び出しと多数のインラインシェルが散在している。これをテスト可能な Python CI ヘルパへ抽出する。

#### T987.1 [終盤][Python] ワークフロー内インラインロジックの `scripts/ci/` 抽出 — 状態: **未着手**
##### T987.1.1 [終盤][Python] プレビュー配信・アーティファクト比較・サマリ生成のインラインスクリプトを `scripts/ci/` Python モジュールへ抽出 — 状態: **未着手**
##### T987.1.2 [終盤][Python] 環境準備・対象選定・キャッシュ判定ロジックを `scripts/ci/` へ統一 — 状態: **未着手**
##### T987.1.3 [終盤][CI] `.github/workflows/*.yml`（14 本）を宣言的な `python3 scripts/ci/...` 呼び出し中心へ簡素化 — 状態: **未着手**

#### T987.2 [終盤][テスト] CI ヘルパのローカル単体テスト化 — 状態: **未着手**
##### T987.2.1 [終盤][テスト] `scripts/ci/` の主要分岐（失敗判定・サマリ整形・対象選定）を `pytest` でローカル検証可能にする — 状態: **未着手**
##### T987.2.2 [終盤][テスト] `workflows-check` で全 14 ワークフローの構文・呼び出し先実在を検証 — 状態: **未着手**
##### T987.2.3 [終盤][CI] PR・手動起動で全ワークフローの実行回帰ゼロを確認 — 状態: **未着手**

### T988 [終盤][Python][ランタイム] `forward/engine.ts`（573 行）・`gpuside.ts`（554 行）のロード時スクラッチ配置・重み表構築を Python 計画へ分離しホットループのみへ純化 — 状態: **未着手**
- 背景: `src/runtime/forward/engine.ts`（573 行）および `gpuside.ts`（554 行）は単一の巨大な生成関数内に「ロード時 1 回限りのスクラッチバッファ割当・層別重みオフセット表構築」と「1 トークン毎のホットループ」が混在している。非ホットパス部分を Python 計画器へ切り出す。

#### T988.1 [終盤][Python] スクラッチ配置・層別オフセット表の Python 計画器抽出 — 状態: **未着手**
##### T988.1.1 [終盤][Python] `createForward` 内のロード時スクラッチオフセット・層別重みテーブル計算を `src/python/engine/plan.py` へ移行 — 状態: **未着手**
##### T988.1.2 [終盤][Python] `gpuside.ts` のロード時ハイブリッド配置テーブル計算を Python 計画器へ移行 — 状態: **未着手**
##### T988.1.3 [終盤][整理] `engine.ts`・`gpuside.ts` を Python が渡すフラットなオフセット表を読むだけの純粋な 1 トークン実行ホットループへ縮退 — 状態: **未着手**

#### T988.2 [終盤][ベンチマーク] 推論速度非劣化と数値一致の検証 — 状態: **未着手**
##### T988.2.1 [終盤][テスト] 全モデル家族（Llama・Qwen3.5・Gemma 3/4・MoE・3 値・MXFP4）で分離前後のビット／許容誤差一致を確認 — 状態: **未着手**
##### T988.2.2 [終盤][ベンチマーク] CPU・WebGPU の decode tok/s および prefill ms/tok に劣化がないことを計測確認 — 状態: **未着手**
##### T988.2.3 [終盤][テスト] `tests/runtime/`・`tests/gpu/` 全契約テスト通過を確認 — 状態: **未着手**

### T989 [終盤][Python][ランタイム] `gpu/block.ts` 初期化計画・`forward/threads.ts` スレッド分割計画の Python 分離と TS 設定ファイル整理 — 状態: **未着手**
- 背景: `gpu/block.ts`（538 行）のロード時ブロック容量計算（`prepare`・`roomFor`）と `forward/threads.ts`（374 行）のスレッド数／行分割計画・理由文言は非ホットパスであり Python 計画器へ切り出せる。また全 Python 化完了後に不要となる TS テスト設定（`tsconfig.tests.json`・`vitest.config.ts`・`bunfig.toml`）を最終整理する。

#### T989.1 [終盤][Python] `gpu/block.ts`・`forward/threads.ts` の計画ロジック Python 分離 — 状態: **未着手**
##### T989.1.1 [終盤][Python] `gpu/block.ts` のブロック容量算出（`roomFor`）とバインド記述生成を Python 計画器へ移行 — 状態: **未着手**
##### T989.1.2 [終盤][Python] `forward/threads.ts` のスレッド数・行チャンク分割計画・`shortWords` 文言を Python 計画器へ移行 — 状態: **未着手**
##### T989.1.3 [終盤][整理] TS 側 `block.ts`・`threads.ts` をコマンド発行と `Atomics` 同期実行のみへ純化し、`tests/runtime/`・Dawn CI で一致を確認 — 状態: **未着手**

#### T989.2 [終盤][整理] Python 化完了後の TS 設定ファイル最小化 — 状態: **未着手**
##### T989.2.1 [終盤][整理] `T974`〜`T986` 完了後に不要となった `tsconfig.tests.json`・`vitest.config.ts`・`bunfig.toml` を撤去 — 状態: **未着手**
##### T989.2.2 [終盤][整理] 残存 TS（ホットパス＋最小ブラウザ接着）用の最小 `tsconfig` へ集約 — 状態: **未着手**
##### T989.2.3 [終盤][テスト] `npm run types`・`npm run lint`・`npm run build`・全 `pytest` の通過を確認 — 状態: **未着手**

### T990 [終盤][Python][推論] サンプリング処理（`kernels/kernel/sample.ts` 337 行の重複除去）の `engine/sampler.py` 単一正本化 — 状態: **未着手**
- 背景: `kernels/kernel/sample.ts`（337 行）は `argmax` 以外に `penalize`・`DRY`・`temperature`・`top-k`・`min-p`・`top-p` を AssemblyScript で再実装しており `src/python/engine/sampler.py` と二重管理になっている。サンプリングは 1 トークンあたり 1 回しか走らないため、`argmax`（および大語彙 Top-K 事前抽出）のみ WASM/WGSL に残し、本体を `engine/sampler.py` 単一正本へ統合する。

#### T990.1 [終盤][Python] `engine/sampler.py` への全バックエンド共通サンプリング統合 — 状態: **未着手**
##### T990.1.1 [終盤][Python] CPU・WebGPU 共通でロジット（または Top-K 候補）を `engine/sampler.py` へ渡す統一インターフェースを実装 — 状態: **未着手**
##### T990.1.2 [終盤][Python] `DRY`・`presence`・`frequency`・`logit_bias`・文法制約（`T916`）・Mirostat（`T959`）の全バックエンド一元実行を結線 — 状態: **未着手**
##### T990.1.3 [終盤][整理] `kernels/kernel/sample.ts` から重複サンプリング関数を撤去し高速 `argmax` / Top-K 抽出のみへ縮小 — 状態: **未着手**

#### T990.2 [終盤][ベンチマーク] 1 トークンあたりオーバーヘッド計測と決定論的一致検証 — 状態: **未着手**
##### T990.2.1 [終盤][ベンチマーク] 語彙 32k / 128k / 256k での Python サンプラ呼出オーバーヘッド（ms/tok）を計測し 1% 未満を確認 — 状態: **未着手**
##### T990.2.2 [終盤][テスト] 固定シードでの CPU・WebGPU・Python 単体の出力トークン完全一致を `pytest` で検証 — 状態: **未着手**
##### T990.2.3 [終盤][テスト] WASM バイナリサイズ削減量と `tests/kernels/` 全通過を確認 — 状態: **未着手**

### T991 [終盤][Python][評価] `forward/{engineloop,attention,ffn,linear,convolution}.ts`（1,048 行）の Python 層駆動（`modelforward.py`）移行可否ベンチと段階統合 — 状態: **未着手**
- 背景: `src/python/engine/modelforward.py`（307 行）＋`engine/kernels.py`（`ctypes.CDLL`）が既に Python 側順伝播を持つ一方、`src/runtime/forward/{engineloop,attention,ffn,linear,convolution}.ts`（1,048 行）に層ディスパッチが重複している。1 層・1 トークン単位の Python 外側ループ駆動で速度劣化が許容範囲（数%以内）に収まるかを実測し、可能な範囲を Python 正本へ統合する。

#### T991.1 [終盤][評価] Python 外側ループ駆動（`ctypes.CDLL` / WebGPU バッチ送信）のオーバーヘッド実測 — 状態: **未着手**
##### T991.1.1 [終盤][ベンチマーク] 1 層ごとの Python→WASM（`ctypes.CDLL`）呼出コストと現行 TS `engineloop.ts` の tok/s 差を PC・iPhone・Android で計測 — 状態: **未着手**
##### T991.1.2 [終盤][ベンチマーク] 1 層／バッチ単位の Python→WebGPU 駆動オーバーヘッドを実測比較 — 状態: **未着手**
##### T991.1.3 [終盤][設計] 実測に基づき「Python 駆動へ統合する層制御」と「TS ホットループに据え置く層制御」の最終境界を確定 — 状態: **未着手**

#### T991.2 [終盤][Python] 許容範囲内の層ディスパッチ統合と重複 TS 削減 — 状態: **未着手**
##### T991.2.1 [終盤][Python] 速度劣化が許容範囲の非マルチスレッド／状態層／拡張層ディスパッチを `modelforward.py` 正本へ統合 — 状態: **未着手**
##### T991.2.2 [終盤][整理] 統合済み重複層制御を `forward/{engineloop,attention,ffn,linear,convolution}.ts` から削減 — 状態: **未着手**
##### T991.2.3 [終盤][テスト] 統合後の全モデル家族参照一致と `/benchmark/` 実測回帰ゼロを検証 — 状態: **未着手**

### T992 [終盤][Python][WebGPU] WebGPU 層別コマンド発行ロジック（`gpu/` 8 本計 1,609 行）の Python ディスパッチテープ生成＋極薄 TS リプレイ層化 — 状態: **未着手**
- 背景: `src/runtime/gpu/{tokens,tokenrun,attention,tokenattention,linear,moe,convolution,mxfp4}.ts`（計 1,609 行）は層種別・量子化種別ごとの条件分岐と `dispatchWorkgroups` 組立を TS で手書きしている。モデルロード時に Python（`src/python/gpu/dispatch_plan.py`）がフラットなディスパッチ命令列（パイプライン ID・バインド群 ID・`gx/gy/gz`）を生成し、TS 側は数十行のテープ再生ループのみとすることで、速度劣化ゼロで WebGPU 層制御を Python 正本化できる。

#### T992.1 [終盤][Python] Python ディスパッチテープ生成器（`src/python/gpu/dispatch_plan.py`）の実装 — 状態: **未着手**
##### T992.1.1 [終盤][Python] Decode（1 トークン）・Prefill（ブロック）の層別ディスパッチ命令列生成を `src/python/gpu/dispatch_plan.py` に実装 — 状態: **未着手**
##### T992.1.2 [終盤][Python] Attention・MoE・Convolution・MXFP4 拡張層と uniform 更新オフセットのテープ生成を実装 — 状態: **未着手**
##### T992.1.3 [終盤][WebGPU] 生成されたフラット命令列を `GPUComputePassEncoder` へ流し込む極薄 TS リプレイ層（約 80 行）を実装 — 状態: **未着手**

#### T992.2 [終盤][テスト][性能] 既存 8 ファイルの縮退と速度・数値完全一致検証 — 状態: **未着手**
##### T992.2.1 [終盤][整理] `gpu/{tokens,tokenrun,attention,tokenattention,linear,moe,convolution,mxfp4}.ts` の分岐・組立コードを撤去しリプレイ層へ統合 — 状態: **未着手**
##### T992.2.2 [終盤][テスト] Dawn CI で全モデル家族の出力ロジット完全一致を検証 — 状態: **未着手**
##### T992.2.3 [終盤][ベンチマーク] iPhone Safari・Android 実機で decode / prefill 速度非劣化を確認 — 状態: **未着手**

### T993 [終盤][Python][Worker] `src/runtime/worker.ts`（288 行）のメッセージルータ・`loadOf`/`generate` 制御の Python RPC コントローラ集約 — 状態: **未着手**
- 背景: `src/runtime/worker.ts`（288 行）は `loadOf`（122 行）・`generate`（53 行）・`translationSaid`・`receive` の Worker 側ビジネスフローを TS で保持している。Pyodide 起動後は Python 側 RPC コントローラ（`src/python/engine/worker_rpc.py`）へ全コマンドを委譲し、`worker.ts` を約 40 行の `onmessage`/`postMessage` 橋渡しのみへ縮退する。

#### T993.1 [終盤][Python] Python Worker RPC コントローラ（`src/python/engine/worker_rpc.py`）の実装 — 状態: **未着手**
##### T993.1.1 [終盤][Python] `init`・`load`・`generate`・`translate`・`cancel` の状態遷移を `src/python/engine/worker_rpc.py` へ集約 — 状態: **未着手**
##### T993.1.2 [終盤][Python] 進捗イベント・エラー通知・キャンセル競合制御を Python RPC 層へ統一 — 状態: **未着手**
##### T993.1.3 [終盤][整理] `src/runtime/worker.ts` を約 40 行の `onmessage` → Python 委譲と `postMessage` 転送のみの極薄グルーへ縮小 — 状態: **未着手**

#### T993.2 [終盤][テスト] Worker RPC 契約と中断・エラー復帰の検証 — 状態: **未着手**
##### T993.2.1 [終盤][テスト] `pytest` で全メッセージ種別・途中中断・例外通知の単体テストを網羅 — 状態: **未着手**
##### T993.2.2 [終盤][テスト] 連続モデル切替・同時リクエスト拒否の境界テストを追加 — 状態: **未着手**
##### T993.2.3 [終盤][テスト] ブラウザ E2E でチャット生成・翻訳・モデル切替・キャンセルの回帰ゼロを確認 — 状態: **未着手**

### T994 [終盤][Python][配信] `scripts/python_archive.py` の機能別アーカイブ遅延分割（`core` / `converter` / `gpu` / `benchmark` / `ui`）と Pyodide オンデマンド展開 — 状態: **未着手**
- 背景: 現行 `scripts/python_archive.py` は `engine.zip`・`converter.zip` の 2 分割のみであり、`T966`〜`T993` で Python モジュール群（`gpu/`・`benchmark/`・`ui/`・WGSL 生成器等）が増えると全訪問時に読み込む `engine.zip` が肥大化する。機能別に再現可能 ZIP を分割し、必要時のみ Pyodide へ遅延展開する基盤を整備する。

#### T994.1 [終盤][Python] 機能別再現可能アーカイブ分割とサイズ予算管理 — 状態: **未着手**
##### T994.1.1 [終盤][Python] `scripts/python_archive.py` を拡張し `core`・`converter`・`gpu`・`benchmark`・`ui` の決定論的 ZIP 分割生成を実装 — 状態: **未着手**
##### T994.1.2 [終盤][Python] 各アーカイブのファイルサイズ上限予算チェックと差分レポートを追加 — 状態: **未着手**
##### T994.1.3 [終盤][Worker] `worker/pyodide.ts` に必要機能の初回利用時のみ対応 ZIP を取得・`unpackArchive` する遅延ローダを追加 — 状態: **未着手**

#### T994.2 [終盤][テスト] アーカイブ網羅・重複禁止・起動時間回帰検証 — 状態: **未着手**
##### T994.2.1 [終盤][テスト] `src/python/` の全 `.py` がちょうど 1 つのアーカイブに収まり漏れ・重複がないことを検証する `pytest` 契約を追加 — 状態: **未着手**
##### T994.2.2 [終盤][テスト] 遅延アーカイブ未取得→初回アクセス展開→2 回目キャッシュ再利用の E2E テストを追加 — 状態: **未着手**
##### T994.2.3 [終盤][ベンチマーク] チャット初回起動時の Python 展開サイズと起動時間（ms）が分割前より短縮されることを実測確認 — 状態: **未着手**

### T995 [終盤][Python][信頼性] Pyodide JS↔Python FFI 境界のゼロコピー転送・`PyProxy` リーク自動検知とライフサイクル統一 — 状態: **未着手**
- 背景: `T966`〜`T993` で Python 化が進むほど JS↔Python 間の FFI 往復が増える。`PyProxy.destroy()` 漏れや不要な配列コピーは iPhone Safari 等の低 RAM 環境でメモリリーク・Jetsam OOM の原因になるため、安全な FFI ラッパと自動リーク検査を整備する。

#### T995.1 [終盤][Python] ゼロコピー `memoryview` / `TypedArray` 橋渡しと `PyProxy` 自動解放ラッパ — 状態: **未着手**
##### T995.1.1 [終盤][ランタイム] `toJs({ create_proxies: false })`・`create_pyproxies` 抑制・`try/finally` 自動 `destroy()` を強制する共通 FFI ヘルパを整備 — 状態: **未着手**
##### T995.1.2 [終盤][Python] 大容量テンソル・ロジット・ディスパッチテープの受け渡しをコピー無し `memoryview` / `Uint32Array` ビューへ統一 — 状態: **未着手**
##### T995.1.3 [終盤][テスト] ゼロコピー転送のバッファ非複製と例外発生時の確実な `destroy()` を単体テストで検証 — 状態: **未着手**

#### T995.2 [終盤][テスト] `PyProxy` リーク自動検知テストの導入 — 状態: **未着手**
##### T995.2.1 [終盤][テスト] 長時間生成・モデル切替・ベンチマーク反復後に未解放 `PyProxy` 数が 0 であることを検証する回帰テストを追加 — 状態: **未着手**
##### T995.2.2 [終盤][実機] iPhone Safari 模擬メモリ負荷下で FFI 経由ヒープ増加が定数範囲内に収まることを確認 — 状態: **未着手**
##### T995.2.3 [終盤][CI] FFI 境界の `PyProxy` リーク・メモリ増加回帰を CI で常時チェック — 状態: **未着手**

### T996 [終盤][Python][起動] `src/python/` 遅延 import 最適化・循環依存禁止ゲート・`python_facts.py` 生成物最小化（Pyodide コールドスタート予算化） — 状態: **未着手**
- 背景: `T966`〜`T995` で `src/python/` モジュール数が増大する際、初回 `import llm` で重いサブモジュールや不要な NumPy 依存を即時読み込みするとモバイルの Pyodide コールドスタートが悪化する。遅延 import 設計・循環参照検査・`scripts/python_facts.py` 生成物の最小化を仕組み化する。

#### T996.1 [終盤][Python] 遅延 import 最適化と循環依存・起動時間ゲート — 状態: **未着手**
##### T996.1.1 [終盤][Python] `src/python/` 全体の import グラフを解析し、`core` 初期化時に変換・ベンチ・GPU 計画・マルチモーダル系が即時ロードされないよう遅延 import 化 — 状態: **未着手**
##### T996.1.2 [終盤][テスト] 循環 import 禁止を静的検証する `pytest` ゲートを追加 — 状態: **未着手**
##### T996.1.3 [終盤][テスト] 初回 `import llm` 所要時間上限（`python3 -X importtime` 計測）を検証する回帰テストを追加 — 状態: **未着手**

#### T996.2 [終盤][整理] `scripts/python_facts.py`（`src/runtime/built/facts/`）の最小化 — 状態: **未着手**
##### T996.2.1 [終盤][整理] `T968`〜`T970` 完了後に不要となった `src/runtime/built/facts/` 事前生成 TS モジュールを棚卸し — 状態: **未着手**
##### T996.2.2 [終盤][整理] `scripts/python_facts.py` の出力を Pyodide 起動前ブートストラップに必要な最小集合のみへ縮退 — 状態: **未着手**
##### T996.2.3 [終盤][テスト] 最小化後の `make python`・`npm run build`・ブラウザ初回起動の回帰ゼロを確認 — 状態: **未着手**

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
