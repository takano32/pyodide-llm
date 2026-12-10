# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T920 [低][カタログ][UX] 大型・3 値モデルのメモリ警告閾値統一（`T691` 残課題）と `maxBufferSize` 連動互換ガイド — 未着手
  - [ ] T920.1 [低][カタログ] 4 GB / 8 GB / 16 GB 警告閾値と文面の統一（`T691` 残課題解消） — 未着手
    - [ ] T920.1.1 [低][設計] Ternary Bonsai 4B（4 GB 端末）・Saluki 27B（8 GB 端末）・約 8,000 MB 対 16 GB 表記の統一閾値仕様を確定 — 未着手
    - [ ] T920.1.2 [低][カタログ] `src/models/memory.ts` の警告判定ロジックを新閾値仕様へ更新 — 未着手
    - [ ] T920.1.3 [低][カタログ] `catalog/models.json` のメモリ警告文面を全モデル一括統一 — 未着手
  - [ ] T920.2 [低][UI] WebGPU `maxBufferSize`・モバイル上限に連動した `ModelPicker` 互換バッジ表示 — 未着手
    - [ ] T920.2.1 [低][UI] 端末メモリおよび `adapter.limits.maxBufferSize` とモデル要件を照合する適合判定関数を実装 — 未着手
    - [ ] T920.2.2 [低][UI] `ModelPicker.tsx` に超過モデルの事前注意バッジを表示 — 未着手
    - [ ] T920.2.3 [低][UI] 超過モデル選択時に軽量代替モデルへの案内リンクを表示 — 未着手
  - [ ] T920.3 [低][テスト] カタログ整合性と `ModelPicker` 互換バッジの契約テスト — 未着手
    - [ ] T920.3.1 [低][テスト] `tests/contracts/models-check.ts` を新閾値に合わせて更新し全 237 モデルの整合を検証 — 未着手
    - [ ] T920.3.2 [低][テスト] `tests/contracts/picker-ui-check.ts` へ低 `maxBufferSize`（683 MiB）時のバッジ表示テストを追加 — 未着手
    - [ ] T920.3.3 [低][テスト] 高メモリ端末条件で不要な警告バッジが出ないことを回帰テストで確認 — 未着手
- [ ] T921 [低][CI][ベンチマーク] `Run quick`（`?run=quick`・`T900`）の `bench-check.ts` ブラウザ E2E 編入 — 未着手
  - [ ] T921.1 [低][テスト] `tests/bench/bench-check.ts` への `?run=quick` 実行検証追加 — 未着手
    - [ ] T921.1.1 [低][テスト] `tests/bench/bench-check.ts` に `?run=quick` 実行フラグと 4 セクション（`device`・`cpu`・`gpu`・`nextgen`）完走アサーションを追加 — 未着手
    - [ ] T921.1.2 [低][テスト] 5 段階 GPU 計画（`quick` モード）および重い 19 段階ステップ除外の検証を追加 — 未着手
    - [ ] T921.1.3 [低][テスト] `?run=quick` 終了後の Markdown・JSON エクスポート構造と必須キー整合を検証 — 未着手
  - [ ] T921.2 [低][CI] CI ワークフロー編入とモバイル軽量モード回帰監視 — 未着手
    - [ ] T921.2.1 [低][CI] `.github/workflows/bench.yml` へ `?run=quick` E2E 検証ジョブを編入 — 未着手
    - [ ] T921.2.2 [低][CI] `?run=quick` 完走時間・メモリ上限の閾値アラートを CI へ追加 — 未着手
    - [ ] T921.2.3 [低][CI] 失敗時にスクリーンショット・コンソールログをアーティファクト保存する設定を追加 — 未着手
  - [ ] T921.3 [低][ドキュメント] 運用手順の追記と実行確認 — 未着手
    - [ ] T921.3.1 [低][ドキュメント] `docs/notes/dev-setup.md` にローカル `?run=quick` E2E 実行手順を追記 — 未着手
    - [ ] T921.3.2 [低][ドキュメント] `docs/agents/verification.md` に `?run=quick` 回帰確認項目を追記 — 未着手
    - [ ] T921.3.3 [低][テスト] CI（`bench.yml`）上で `?run=quick` ジョブの初回グリーン通過を確認 — 未着手
- [ ] T922 [低][マルチモーダル][UX] マルチモーダル添付 UX 拡充（貼付・複数画像・パッチ予算表示・モバイル軽量リサイズ） — 未着手
  - [ ] T922.1 [低][UI] 画像添付導線と複数画像プレビュー UI の強化 — 未着手
    - [ ] T922.1.1 [低][UI] `src/page/image.ts` へクリップボード貼付（Ctrl+V / Cmd+V）による画像取込を実装 — 未着手
    - [ ] T922.1.2 [低][UI] チャット入力エリアへのドラッグ＆ドロップ画像取込を実装 — 未着手
    - [ ] T922.1.3 [低][UI] 複数画像のサムネイル一覧・個別削除・並び替えプレビュー UI を実装 — 未着手
  - [ ] T922.2 [低][実機][Python] パッチトークン予算表示とモバイル高解像度画像の自動軽量リサイズ — 未着手
    - [ ] T922.2.1 [低][Python] Python 側 `mmproj.py` のパッチ計算と連動した想定消費トークン数・メモリ目安表示を実装 — 未着手
    - [ ] T922.2.2 [低][実機] iPhone 写真ライブラリ由来の高解像度画像（EXIF 回転補正含む）をモデル上限解像度へ事前縮小 — 未着手
    - [ ] T922.2.3 [低][実機] 非対応ファイル形式・サイズ超過時の安全エラーメッセージと添付クリアを実装 — 未着手
  - [ ] T922.3 [低][テスト] マルチモーダル添付 UX の単体・E2E 検証 — 未着手
    - [ ] T922.3.1 [低][テスト] パッチ消費トークン算出と EXIF 回転補正リサイズの単体テストを追加 — 未着手
    - [ ] T922.3.2 [低][テスト] `tests/browser/` に複数画像貼付・並び替え・削除の E2E テストを追加 — 未着手
    - [ ] T922.3.3 [低][テスト] サイズ超過・非対応形式添付時のエラー表示と復帰を E2E で検証 — 未着手
- [ ] T923 [低][品質][評価] Python 正本による量子化フォーマット横断の自動品質回帰ベンチ（Q8_0 / Q4_K / MXFP4 / 3 値 / 1-bit） — 未着手
  - [ ] T923.1 [低][Python] 多言語・タスク横断ミニ評価セットと評価ランナー構築 — 未着手
    - [ ] T923.1.1 [低][Python] `tests/eval/` に日本語・英語・コード・翻訳の固定ミニ評価データセットを整備 — 未着手
    - [ ] T923.1.2 [低][Python] 量子化形式横断で Perplexity・厳密一致率・BLEU/chrF を算出する Python 評価ランナーを実装 — 未着手
    - [ ] T923.1.3 [低][評価] Q8_0・Q4_K・MXFP4・3 値・1-bit 各形式のベースライン値を計測し JSON 記録 — 未着手
  - [ ] T923.2 [低][Python] 品質劣化閾値判定と Markdown 比較レポート生成 — 未着手
    - [ ] T923.2.1 [低][Python] ベースライン比の Perplexity 悪化・一致率低下の閾値判定ロジックを実装 — 未着手
    - [ ] T923.2.2 [低][Python] フォーマット横断の Markdown 比較表・差分ハイライト自動生成を実装 — 未着手
    - [ ] T923.2.3 [低][Python] 評価結果 JSON のスキーマ検証と履歴差分比較コマンドを追加 — 未着手
  - [ ] T923.3 [低][CI][テスト] 回帰ベンチ単体テストと CI ワークフロー統合 — 未着手
    - [ ] T923.3.1 [低][テスト] ダミーロジット入力での Perplexity / chrF 算出と劣化検知発火を `pytest` で検証 — 未着手
    - [ ] T923.3.2 [低][CI] 量子化・カーネル変更 PR 時の自動品質回帰チェックジョブを追加 — 未着手
    - [ ] T923.3.3 [低][CI] 手動起動ワークフローで全形式比較レポートを `GITHUB_STEP_SUMMARY` へ出力 — 未着手
- [ ] T925 [低][開発者体験][Python] モデル診断・トークン確率（Top-k / Logprobs）＆レイヤー検査ビューアの Python 実装 — 未着手
  - [ ] T925.1 [低][Python] Python 側 Top-k 確率・エントロピー・層別診断トレース API — 未着手
    - [ ] T925.1.1 [低][Python] `generation.py`・`sampler.py` に任意有効化できる Top-k 候補確率・Logprobs 抽出フックを実装 — 未着手
    - [ ] T925.1.2 [低][Python] トークン別エントロピーと生成時間（ms）の診断メタデータ集計を実装 — 未着手
    - [ ] T925.1.3 [低][Python] 層別活性値レンジ（min/max/norm）と NaN/Inf 発生層を要約する診断ダンプ機能を実装 — 未着手
  - [ ] T925.2 [低][UI] トークン確率インスペクタと診断レポートコピー UI — 未着手
    - [ ] T925.2.1 [低][UI] 回答トークンのホバー／タップで Top-5 候補・確率・生成 ms を表示するインスペクタ UI を実装 — 未着手
    - [ ] T925.2.2 [低][UI] 層別診断サマリの表示パネルと異常層ハイライトを実装 — 未着手
    - [ ] T925.2.3 [低][UI] 診断データの JSON / Markdown コピーボタンと診断モード切替トグルを追加 — 未着手
  - [ ] T925.3 [低][テスト] 診断精度・ゼロオーバーヘッド検証 — 未着手
    - [ ] T925.3.1 [低][テスト] `pytest` で Top-k 確率合計・エントロピー計算・NaN 検知精度を検証 — 未着手
    - [ ] T925.3.2 [低][テスト] 診断モードオフ時のゼロオーバーヘッドとオン時の生成トークン完全一致を検証 — 未着手
    - [ ] T925.3.3 [低][テスト] インスペクタポップオーバー表示とコピー出力形式の UI 契約テストを追加 — 未着手
- [ ] T926 [低][実機][Python] マルチ端末ベンチマーク JSON 集約（Python）と `docs/performance.md` 実測比較表の自動生成 — 未着手
  - [ ] T926.1 [低][Python] `/benchmark/` JSON 集約・比較表生成スクリプトの実装 — 未着手
    - [ ] T926.1.1 [低][Python] `docs/notes/benchmarks/*.json` の共通スキーマ検証と正規化ローダを実装 — 未着手
    - [ ] T926.1.2 [低][Python] `scripts/summarize_benchmarks.py` で端末横断 Markdown 比較表の生成ロジックを実装 — 未着手
    - [ ] T926.1.3 [低][Python] `scripts/summarize_benchmarks.py` に `--check` 差分検知モードを追加 — 未着手
  - [ ] T926.2 [低][ドキュメント] 実測アーカイブ拡充と `docs/performance.md` 同期 — 未着手
    - [ ] T926.2.1 [低][記録] iPhone Safari（2026-12-10）をはじめ手元実機の JSON アーカイブを `docs/notes/benchmarks/` へ統一形式で保存 — 未着手
    - [ ] T926.2.2 [低][ドキュメント] `docs/performance.md` に自動生成マーカー区間を配置し実測比較表を同期 — 未着手
    - [ ] T926.2.3 [低][ドキュメント] 新規端末 JSON 追加手順を `docs/notes/benchmarks/README.md` に記載 — 未着手
  - [ ] T926.3 [低][テスト][CI] 集計単体テストとドリフト防止 CI 組み込み — 未着手
    - [ ] T926.3.1 [低][テスト] `pytest` で複数端末 JSON（`Run quick`・`Run all` 混在）の集計と欠損フィールド処理を検証 — 未着手
    - [ ] T926.3.2 [低][テスト] `--check` が意図的な表ドリフトを非ゼロ終了で検出することを `pytest` で検証 — 未着手
    - [ ] T926.3.3 [低][CI] `tests.yml` へ `summarize_benchmarks.py --check` を編入 — 未着手
- [ ] T927 [低][UI][i18n] 3 ページ（チャット・`/benchmark/`・`/decide/`）の日英自動切替（i18n）とキーボード操作・a11y 完全対応 — 未着手
  - [ ] T927.1 [低][UI] 日英メッセージカタログ整備と自動・手動言語切替 — 未着手
    - [ ] T927.1.1 [低][UI] チャット・`/benchmark/`・`/decide/` の全固定文言を抽出し日英メッセージ辞書（`ja`/`en`）を整備 — 未着手
    - [ ] T927.1.2 [低][UI] `navigator.language` 初期判定・手動言語切替トグル・`localStorage` 永続化を 3 ページへ実装 — 未着手
    - [ ] T927.1.3 [低][UI] 動的ステータス文言（進捗・エラー・単位表記）のプレースホルダ補間対応を実装 — 未着手
  - [ ] T927.2 [低][UI] キーボードショートカットと 3 ページ a11y 補完 — 未着手
    - [ ] T927.2.1 [低][UI] 送信・生成停止（Esc）・モデル検索（`/`）・新規会話のキーボードショートカットを実装 — 未着手
    - [ ] T927.2.2 [低][UI] ショートカット一覧モーダルと `?` キー起動を実装 — 未着手
    - [ ] T927.2.3 [低][UI] 3 ページの ARIA 属性・フォーカスリング・モーダルフォーカストラップを補完 — 未着手
  - [ ] T927.3 [低][テスト] i18n 辞書整合テストと 3 ページ a11y 契約検証 — 未着手
    - [ ] T927.3.1 [低][テスト] 日英キー欠落・余剰キー・プレースホルダ不一致を検出する静的テストを追加 — 未着手
    - [ ] T927.3.2 [低][テスト] `tests/contracts/ui-a11y-check.ts` を `/benchmark/`・`/decide/` を含む 3 ページ全体へ拡張 — 未着手
    - [ ] T927.3.3 [低][テスト] 言語切替後のリロード保持とキーボード操作完走をブラウザテストで検証 — 未着手
- [ ] T930 [低][API][エコシステム] OpenAI 互換ストリーミング API ファサード（`chat.completions` 互換 JS/Python クライアント） — 未着手
  - [ ] T930.1 [低][Python] Python 側 OpenAI 互換リクエスト／チャンク整形 — 未着手
    - [ ] T930.1.1 [低][Python] `src/python/engine/openai_compat.py` で `chat.completions` 互換リクエスト正規化と引数検証を実装 — 未着手
    - [ ] T930.1.2 [低][Python] 非ストリーミング応答の `choices`・`usage` 集計フォーマットを実装 — 未着手
    - [ ] T930.1.3 [低][Python] `stream: true` 用の `chat.completion.chunk` デルタ生成と `finish_reason` 付与を実装 — 未着手
  - [ ] T930.2 [低][API] 薄いブラウザクライアントラッパ公開 — 未着手
    - [ ] T930.2.1 [低][API] Worker を包む `createLocalClient()` と `chat.completions.create()` 非ストリーミング呼び出しを実装 — 未着手
    - [ ] T930.2.2 [低][API] `AsyncIterable` ストリーミング返却と `AbortSignal` による途中中断を実装 — 未着手
    - [ ] T930.2.3 [低][API] TypeScript 型定義エクスポートとエラーコードの OpenAI 形式正規化を整備 — 未着手
  - [ ] T930.3 [低][テスト][ドキュメント] OpenAI 互換検証と利用サンプル整備 — 未着手
    - [ ] T930.3.1 [低][テスト] `pytest` で非ストリーミング／ストリーミング双方の OpenAI スキーマ互換を検証 — 未着手
    - [ ] T930.3.2 [低][テスト] ブラウザクライアントのストリーミング・`AbortSignal` 中断・エラー契約テストを追加 — 未着手
    - [ ] T930.3.3 [低][ドキュメント] 外部アプリからの差し替え利用サンプルと API リファレンスを整備 — 未着手
- [ ] T931 [中][信頼性][実機] OPFS 途中中断キャッシュの自動修復・GC とモバイルサーマルスロットル適応制御 — 未着手
  - [ ] T931.1 [中][OPFS] 不完全・孤立 OPFS キャッシュの自動検知とガベージコレクション — 未着手
    - [ ] T931.1.1 [中][Python] チェックポイントマニフェスト（チャンク数・合計バイト・版）の整合検証ロジックを Python で実装 — 未着手
    - [ ] T931.1.2 [中][Worker] 起動時の孤立・途中中断 OPFS チャンク自動検出と安全ガベージコレクションを実装 — 未着手
    - [ ] T931.1.3 [中][UI] OPFS 管理 UI へ破損キャッシュ修復・ワンクリック再取得導線を追加 — 未着手
  - [ ] T931.2 [低][実機] モバイル連続生成時のサーマルスロットル検知と適応制御 — 未着手
    - [ ] T931.2.1 [低][Python] 生成中の直近 tok/s 移動平均から熱垂れ低下を検知するロジックを Python 側へ実装 — 未着手
    - [ ] T931.2.2 [低][実機] 熱垂れ検知時のスレッド数／バッチ負荷緩和と回復時の段階復帰ロジックを実装 — 未着手
    - [ ] T931.2.3 [低][UI] 熱垂れ緩和動作中の控えめな状態バッジ表示を実装 — 未着手
  - [ ] T931.3 [中][テスト] OPFS GC・サーマル適応制御の単体・契約テスト — 未着手
    - [ ] T931.3.1 [中][テスト] 途中欠損チャンク・孤立ファイル混在状態での OPFS GC 動作を契約テストで検証 — 未着手
    - [ ] T931.3.2 [低][テスト] 擬似遅延データによる熱垂れ検知・負荷緩和・回復判定を `pytest` で検証 — 未着手
    - [ ] T931.3.3 [中][テスト] 破損キャッシュ修復→再取得 UI 導線の回帰テストを追加 — 未着手
- [ ] T932 [低][OPFS][UX] 変換済み OPFS モデルのファイル書き出し／再取り込みとカスタム設定プリセット共有 — 未着手
  - [ ] T932.1 [低][OPFS] 変換済みチェックポイントの書き出し・再取り込み — 未着手
    - [ ] T932.1.1 [低][OPFS] OPFS 保存済みチェックポイント＋マニフェストのストリーミングファイル書き出しを実装 — 未着手
    - [ ] T932.1.2 [低][OPFS] 書き出しファイルのハッシュ・版整合検証付き OPFS 再取り込みを実装 — 未着手
    - [ ] T932.1.3 [低][UI] ストレージ管理画面へ書き出し・取り込み進捗バーとキャンセル操作を追加 — 未着手
  - [ ] T932.2 [低][UX] カスタムプリセット（モデル・システムプロンプト・生成設定）の URL / JSON 共有 — 未着手
    - [ ] T932.2.1 [低][Python] プリセット定義（モデル・システムプロンプト・生成パラメータ）のシリアライズ・バリデーションを Python で実装 — 未着手
    - [ ] T932.2.2 [低][UI] プリセット保存・一覧切替・URL コピー導線を UI へ追加 — 未着手
    - [ ] T932.2.3 [低][UI] URL クエリ起動時のプリセット自動復元と JSON インポート導線を実装 — 未着手
  - [ ] T932.3 [低][テスト] チェックポイント持ち運び・プリセット共有の回帰検証 — 未着手
    - [ ] T932.3.1 [低][テスト] 書き出し→削除→再取り込み→推論一致の E2E 検証を追加 — 未着手
    - [ ] T932.3.2 [低][テスト] 改ざん・破損アーカイブ取り込み時の安全拒否を単体テストで検証 — 未着手
    - [ ] T932.3.3 [低][テスト] プリセット URL 復元と不正パラメータ拒否の `pytest`・E2E テストを追加 — 未着手
- [ ] T933 [低][UI][Python] 2 モデル／量子化方式の同一プロンプト比較モード（出力・tok/s・TTFT 並列比較） — 未着手
  - [ ] T933.1 [低][Python] 比較セッション管理と差分・速度サマリ整形 — 未着手
    - [ ] T933.1.1 [低][Python] `src/python/engine/compare.py` で 2 モデル実行セッション状態管理を実装 — 未着手
    - [ ] T933.1.2 [低][Python] TTFT・tok/s・使用メモリのメトリクス集計と差分算出を実装 — 未着手
    - [ ] T933.1.3 [低][Python] 出力比較サマリと Markdown 比較表エクスポータを実装 — 未着手
  - [ ] T933.2 [低][UI] 省メモリ逐次実行 2 ペイン比較 UI — 未着手
    - [ ] T933.2.1 [低][UI] モデル A 実行→メモリ完全解放→モデル B 実行の省メモリ逐次オーケストレーションを実装 — 未着手
    - [ ] T933.2.2 [低][UI] 2 ペイン並列出力表示と速度比較バッジ（TTFT・tok/s 比率）を実装 — 未着手
    - [ ] T933.2.3 [低][UI] 比較結果の Markdown コピーボタンと途中中断キャンセル制御を追加 — 未着手
  - [ ] T933.3 [低][テスト] 比較モードの単体・ブラウザ検証 — 未着手
    - [ ] T933.3.1 [低][テスト] `pytest` で比較レポート生成・片側失敗／欠損ケースの整形を検証 — 未着手
    - [ ] T933.3.2 [低][テスト] モデル A 終了後にメモリが解放されてモデル B が起動することを契約テストで検証 — 未着手
    - [ ] T933.3.3 [低][テスト] 2 ペイン表示と途中中断キャンセルをブラウザテストで検証 — 未着手
- [ ] T934 [低][UX][音声] ブラウザ標準 Web Speech API（音声入力・文単位ストリーミング読み上げ）によるゼロ容量ハンズフリー対話 — 未着手
  - [ ] T934.1 [低][Python] 日本語・英語の文境界ストリーミング分割（`sentence_stream.py`） — 未着手
    - [ ] T934.1.1 [低][Python] `src/python/engine/sentence_stream.py` で日英句点・感嘆符・改行による文境界バッファを実装 — 未着手
    - [ ] T934.1.2 [低][Python] コードブロック・URL・Markdown 記号の読み上げ除外フィルタを実装 — 未着手
    - [ ] T934.1.3 [低][Python] 省略記号・小数点・括弧内文末の誤分割防止ルールを実装 — 未着手
  - [ ] T934.2 [低][UI] マイク入力・自動読み上げトグルと非対応ブラウザ安全フォールバック — 未着手
    - [ ] T934.2.1 [低][UI] `SpeechRecognition` 音声入力ボタンと発話確定送信フローを実装 — 未着手
    - [ ] T934.2.2 [低][UI] `speechSynthesis` 文単位読み上げキューと割り込み停止制御（既定オフ）を実装 — 未着手
    - [ ] T934.2.3 [低][UI] Web Speech API 非対応環境での自動非表示・権限拒否時の安全通知を実装 — 未着手
  - [ ] T934.3 [低][テスト] 文分割・音声 UI 契約テスト — 未着手
    - [ ] T934.3.1 [低][テスト] `pytest` で日英混在・Markdown 記号・小数点・省略記号の文分割境界を検証 — 未着手
    - [ ] T934.3.2 [低][テスト] モック `SpeechRecognition` / `speechSynthesis` による開始・中断・キュー消化の契約テストを追加 — 未着手
    - [ ] T934.3.3 [低][テスト] API 未実装環境で例外なく非表示フォールバックすることを契約テストで検証 — 未着手
- [ ] T936 [低][推論][Python] コンテキスト長超過時の自動スライドウィンドウ／Attention Sink 圧縮の Python 実装 — 未着手
  - [ ] T936.1 [低][Python] Attention Sink（先頭保持）＋KV スライド／中間要約圧縮（`context_window.py`） — 未着手
    - [ ] T936.1.1 [低][Python] `src/python/engine/context_window.py` で Attention Sink（先頭システムトークン保持）境界計算を実装 — 未着手
    - [ ] T936.1.2 [低][Python] ローリング KV スライドと RoPE 相対位置再計算を実装 — 未着手
    - [ ] T936.1.3 [低][Python] 非スライド対応モデル向けの中間ターン要約圧縮フォールバックを実装 — 未着手
  - [ ] T936.2 [低][UI] コンテキスト残量バーと自動圧縮通知表示 — 未着手
    - [ ] T936.2.1 [低][UI] チャット入力欄付近に現在トークン数／上限ゲージを表示 — 未着手
    - [ ] T936.2.2 [低][UI] 残量 85% 超過時の注意色切替と自動圧縮予告ツールチップを追加 — 未着手
    - [ ] T936.2.3 [低][UI] 自動圧縮発生時の控えめなトースト通知と圧縮トークン件数表示を実装 — 未着手
  - [ ] T936.3 [低][テスト] コンテキスト圧縮整合性と UI 通知テスト — 未着手
    - [ ] T936.3.1 [低][テスト] `pytest` で `seq_len` 超過時の位置整合・RoPE 位相・Attention Sink 保持を検証 — 未着手
    - [ ] T936.3.2 [低][テスト] `pytest` で中間ターン要約フォールバック発動条件とシステムプロンプト不変性を検証 — 未着手
    - [ ] T936.3.3 [低][テスト] ゲージ更新と圧縮イベント通知表示の契約テストを追加 — 未着手
- [ ] T937 [低][推論][Python] ローカル LoRA アダプタ（`.safetensors`）の変換時マージ（Python 正本） — 未着手
  - [ ] T937.1 [低][Python] LoRA メタ解析と変換時マージ（`src/python/convert/lora.py`） — 未着手
    - [ ] T937.1.1 [低][Python] `src/python/convert/lora.py` で `adapter_config.json`（`r`・`lora_alpha`・`target_modules`）解析を実装 — 未着手
    - [ ] T937.1.2 [低][Python] `lora_A`/`lora_B` テンソル読込とスケーリング加算マージ（$W' = W + (lpha / r) B A$）を実装 — 未着手
    - [ ] T937.1.3 [低][Python] マージ済み重みの再量子化（Q8_0 / Q4_K / 3 値）パイプライン結線を実装 — 未着手
  - [ ] T937.2 [低][UI][OPFS] `?lora=` / ローカル LoRA 指定導線とキャッシュ鍵分離 — 未着手
    - [ ] T937.2.1 [低][UI] URL パラメータ（`?lora=`）の解析と検証ロジックを実装 — 未着手
    - [ ] T937.2.2 [低][UI] カスタムモデル設定欄にローカル LoRA `.safetensors` ファイル選択 UI を追加 — 未着手
    - [ ] T937.2.3 [低][OPFS] ベースモデルと衝突しない LoRA ハッシュ付き OPFS キャッシュ鍵分離を実装 — 未着手
  - [ ] T937.3 [低][テスト] LoRA マージ数値一致とキャッシュ分離の検証 — 未着手
    - [ ] T937.3.1 [低][テスト] `pytest` で小規模ダミーモデルに対する LoRA マージ後の FP32 リファレンス数値一致を検証 — 未着手
    - [ ] T937.3.2 [低][テスト] 不正 `r`・次元不一致・非対応 `target_modules` の明示エラーを `pytest` で検証 — 未着手
    - [ ] T937.3.3 [低][テスト] LoRA 指定時の OPFS キャッシュ鍵分離とマージ済み再起動を E2E で検証 — 未着手
- [ ] T938 [低][品質][Python] Python コードベース厳格化（`pyright` strict 化・`ruff` 拡充・500 行超モジュール分割） — 未着手
  - [ ] T938.1 [低][Python] `pyright`・`ruff` ルール強化と型注釈補完 — 未着手
    - [ ] T938.1.1 [低][Python] `pyproject.toml` の `pyright` 厳格度と `ruff` 検査ルール段階引き上げ設定を整備 — 未着手
    - [ ] T938.1.2 [低][Python] `src/python/convert/` の未注釈関数・暗黙 `Any`・`per-file-ignores` を解消 — 未着手
    - [ ] T938.1.3 [低][Python] `src/python/engine/` の未注釈関数・暗黙 `Any`・`per-file-ignores` を解消 — 未着手
  - [ ] T938.2 [低][整理] 500 行超の `src/python/` 肥大モジュール分割 — 未着手
    - [ ] T938.2.1 [低][整理] `mmproj.py`（576 行）を前処理・モデル変換・検証サブモジュールへ分割 — 未着手
    - [ ] T938.2.2 [低][整理] `document.py`（560 行）をパーサ・チャンク分割・再構築サブモジュールへ分割 — 未着手
    - [ ] T938.2.3 [低][整理] `conduct.py`（524 行）・`layouts.py`（506 行）を責務別サブモジュールへ分割 — 未着手
  - [ ] T938.3 [低][CI][テスト] 厳格化・分割後の全テスト・アーカイブ整合検証 — 未着手
    - [ ] T938.3.1 [低][CI] `npm run lint`（`ruff`＋`pyright`）のゼロエラー通過と CI ゲート適用を確認 — 未着手
    - [ ] T938.3.2 [低][テスト] `scripts/python_archive.py` の再生成と全 `pytest` 通過を確認 — 未着手
    - [ ] T938.3.3 [低][テスト] ブラウザ E2E で分割後のインポート・推論回帰がないことを確認 — 未着手
- [ ] T939 [低][ドキュメント][運用] `CHANGELOG.md` 自動生成（Python）とコントリビュータ向けドキュメント最新化 — 未着手
  - [ ] T939.1 [低][Python] `docs/tasks/T*.md` からの `CHANGELOG.md` 自動生成 — 未着手
    - [ ] T939.1.1 [低][Python] `docs/tasks/T*.md` から日付・タグ・要約を抽出するパーサを `scripts/gen_changelog.py` に実装 — 未着手
    - [ ] T939.1.2 [低][Python] 日付・領域別の決定論的 `CHANGELOG.md` フォーマッタを実装 — 未着手
    - [ ] T939.1.3 [低][Python] `scripts/gen_changelog.py --check` による鮮度・差分検査モードを実装 — 未着手
  - [ ] T939.2 [低][ドキュメント] `docs/notes/adding/` の Python 正本対応と開発ガイド最新化 — 未着手
    - [ ] T939.2.1 [低][ドキュメント] `docs/notes/adding/` のモデル家族追加ガイドを最新 Python 正本構成へ更新 — 未着手
    - [ ] T939.2.2 [低][ドキュメント] 量子化方式・カーネル追加ガイドを最新構成へ更新 — 未着手
    - [ ] T939.2.3 [低][ドキュメント] コントリビュータ向け手順・参照パス一覧の古記述を一掃 — 未着手
  - [ ] T939.3 [低][テスト][CI] 決定論性・リンク切れ検査と CI 編入 — 未着手
    - [ ] T939.3.1 [低][テスト] `pytest` で `gen_changelog.py` の決定論的出力と `--check` 失敗検知を検証 — 未着手
    - [ ] T939.3.2 [低][テスト] `docs/` 全体の内部相対リンク切れ・孤立ページを検出する `pytest` 検査を追加 — 未着手
    - [ ] T939.3.3 [低][CI] リンク切れ・`CHANGELOG.md` 鮮度チェックを `tests.yml` へ編入 — 未着手
- [ ] T940 [低][コンテナ][Python] `Dockerfile` マルチステージ軽量化・`.dockerignore` 追加・COI 対応 Python 静的サーバ化 — 未着手
  - [ ] T940.1 [低][コンテナ] `.dockerignore` 追加と `Dockerfile` マルチステージビルド化 — 未着手
    - [ ] T940.1.1 [低][コンテナ] `.dockerignore` を追加し `.git/`・`node_modules/`・`.tmp/`・`.venv/`・ローカルチェックポイントの混入を排除 — 未着手
    - [ ] T940.1.2 [低][コンテナ] `Dockerfile` をビルド段（Node＋Python）と軽量実行段（Python slim＋`dist/` のみ）のマルチステージへ分割 — 未着手
    - [ ] T940.1.3 [低][コンテナ] 非 root ユーザ実行と `HEALTHCHECK` 命令を `Dockerfile` へ追加 — 未着手
  - [ ] T940.2 [低][Python] COI ヘッダ付与 Python 静的サーバ（`scripts/serve_dist.py`） — 未着手
    - [ ] T940.2.1 [低][Python] `COOP: same-origin`・`COEP: require-corp` と厳密 MIME 型（`.wasm`/`.js`/`.mjs`）を返す `scripts/serve_dist.py` を実装 — 未着手
    - [ ] T940.2.2 [低][セキュリティ] パストラバーサル拒否・ディレクトリ一覧無効化を実装 — 未着手
    - [ ] T940.2.3 [低][Python] 環境変数／CLI 引数でのポート・バインドアドレス・配信ルート指定を実装 — 未着手
  - [ ] T940.3 [低][テスト] 静的サーバ・コンテナイメージの回帰検証 — 未着手
    - [ ] T940.3.1 [低][テスト] `pytest` で `serve_dist.py` の COI ヘッダ付与・MIME 型・404 応答を検証 — 未着手
    - [ ] T940.3.2 [低][テスト] `pytest` で `../` パストラバーサルとディレクトリ列挙の拒否を検証 — 未着手
    - [ ] T940.3.3 [低][テスト] マルチステージビルド後のイメージサイズ削減量と非 root 起動・ヘルスチェックを検証 — 未着手
- [ ] T941 [低][WebGPU][推論] `docs/webgpu.md` 除外条件の段階解消（Gemma 2 `SOFTCAP` Attention と Safari 小モデル GPU 配置） — 未着手
  - [ ] T941.1 [低][WebGPU] Gemma 2 `SOFTCAP` Attention の WebGPU シェーダ対応 — 未着手
    - [ ] T941.1.1 [低][WebGPU] Attention シェーダへ `tanh(score / cap) * cap` の `SOFTCAP` 計算経路を追加 — 未着手
    - [ ] T941.1.2 [低][WebGPU] uniform 構造体へ `softcap` パラメータを追加し `0` 時のゼロオーバーヘッド分岐を実装 — 未着手
    - [ ] T941.1.3 [低][WebGPU] `docs/webgpu.md` 準拠の除外判定から Gemma 2 `SOFTCAP` を解除し GPU ルーティングを有効化 — 未着手
  - [ ] T941.2 [低][WebGPU][実機] Safari（`deviceMemory` 不明）での `maxBufferSize` 基準による小モデル埋め込み／分類器 GPU 配置 — 未着手
    - [ ] T941.2.1 [低][Python] `adapter.limits.maxBufferSize` に対する安全余裕率から小モデル埋め込み／分類器の GPU 配置可否を判定するロジックを実装 — 未着手
    - [ ] T941.2.2 [低][ランタイム] `gpufit` 判定へ Safari 模擬条件（`deviceMemory=undefined`）時の小モデル許可経路を結線 — 未着手
    - [ ] T941.2.3 [低][ドキュメント] `docs/webgpu.md` の除外条件一覧を最新挙動へ更新 — 未着手
  - [ ] T941.3 [低][CI][テスト] `SOFTCAP` 数値一致と Safari `gpufit` 検証 — 未着手
    - [ ] T941.3.1 [低][CI] Dawn CI（`gpu-prompt.yml`）で Gemma 2 `SOFTCAP` Attention の CPU 対比数値一致を検証 — 未着手
    - [ ] T941.3.2 [低][テスト] `gpufit` 単体テストで Safari 模擬条件（`deviceMemory=undefined`, `maxBufferSize=683 MiB`）の許可／拒否境界を検証 — 未着手
    - [ ] T941.3.3 [低][テスト] 既存モデル（`softcap=0`）の数値・性能回帰がないことを確認 — 未着手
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
- [ ] T945 [低][マルチモーダル][Python] Gemma 4 Audio Tower 等に向けたブラウザ音声入力（PCM／メルスペクトログラム）パイプライン — 未着手
  - [ ] T945.1 [低][Python] Python 音声前処理とモデル変換対応 — 未着手
    - [ ] T945.1.1 [低][Python] 16 kHz モノラル PCM リサンプリングを NumPy（`src/python/engine/audio.py`）に実装 — 未着手
    - [ ] T945.1.2 [低][Python] STFT・メルフィルタバンク・対数メルスペクトログラム変換を `src/python/engine/audio.py` に実装 — 未着手
    - [ ] T945.1.3 [低][Python] `convert/families/gemma4.py` の Audio Tower 重み変換・メタデータ出力を実装 — 未着手
  - [ ] T945.2 [低][UI] ブラウザ音声取り込み（ファイル・マイク）と推論接続 — 未着手
    - [ ] T945.2.1 [低][UI] Web Audio API（`AudioContext.decodeAudioData`）で `.wav`/`.mp3`/`.webm` を Float32 PCM 化し Worker へ転送する薄いグルーを実装 — 未着手
    - [ ] T945.2.2 [低][UI] マイク録音キャプチャと音声長さ上限ガードを実装 — 未着手
    - [ ] T945.2.3 [低][UI] チャット入力欄への音声添付・波形プレビュー・削除 UI を実装 — 未着手
  - [ ] T945.3 [低][テスト] 音声前処理精度・取り込み異常系の検証 — 未着手
    - [ ] T945.3.1 [低][テスト] 合成正弦波・音声フィクスチャによるメル特徴量の参照一致を `pytest` で検証 — 未着手
    - [ ] T945.3.2 [低][テスト] Gemma 4 Audio Tower 重み変換と推論前段接続の `pytest` 検証を追加 — 未着手
    - [ ] T945.3.3 [低][テスト] 音声添付・長さ超過拒否・非対応フォーマット時のエラー表示を単体／統合テストで検証 — 未着手
- [ ] T946 [中][品質][Python] Python 単体テスト未網羅モジュール（33 本）のカバレッジ補完とブランチカバレッジ閾値ゲート導入 — 未着手
  - [ ] T946.1 [中][Python] `coverage.py` 計測基盤と未網羅モジュールの棚卸し — 未着手
    - [ ] T946.1.1 [中][Python] `pyproject.toml` に `[tool.coverage.run]` / `[tool.coverage.report]` 設定を追加 — 未着手
    - [ ] T946.1.2 [中][Python] `src/python/` 全体の行・分岐カバレッジ現状レポートを自動算出し未網羅箇所を可視化 — 未着手
    - [ ] T946.1.3 [中][Python] 直接テスト欠落 33 モジュール（`convert/` 12 本・`engine/` 21 本）の優先順位と目標カバレッジ表を策定 — 未着手
  - [ ] T946.2 [中][テスト] `convert/`・`engine/` 欠落単体テストの段階追加 — 未着手
    - [ ] T946.2.1 [中][テスト] `convert/` 未網羅モジュール（`config`/`family`/`gguf_tokenizer`/`grids`/`mlx`/`readers`/`stream`/`vocabulary` 等）の境界値・異常系 `pytest` を追加 — 未着手
    - [ ] T946.2.2 [中][テスト] `engine/` コア未網羅モジュール（`decide`/`generation`/`layers`/`layouts`/`model`/`modelforward` 等）の決定論的検証 `pytest` を追加 — 未着手
    - [ ] T946.2.3 [中][テスト] `engine/` 補助未網羅モジュール（`packing`/`sampler`/`video` 等）の `pytest` を追加 — 未着手
  - [ ] T946.3 [中][CI] カバレッジ下限ラチェットゲート導入と可視化 — 未着手
    - [ ] T946.3.1 [中][CI] `pytest --cov` の最小カバレッジ下限（ラチェット方式）チェックを `tests.yml` へ組み込み — 未着手
    - [ ] T946.3.2 [中][CI] PR ごとの行・分岐カバレッジ要約を `GITHUB_STEP_SUMMARY` へ出力 — 未着手
    - [ ] T946.3.3 [中][ドキュメント] ローカルでのカバレッジ計測・HTML レポート確認手順を `docs/agents/verification.md` へ追記 — 未着手
- [ ] T947 [低][WASM][性能] `kernels/` ビルド最適化（`wasm-opt`・サイズ予算）と `wasm64`（4 GiB 超アドレス空間）自動回帰ハーネス拡充 — 未着手
  - [ ] T947.1 [低][WASM] `kernels/build.py` のサイズ計測と `wasm-opt` 適用検証 — 未着手
    - [ ] T947.1.1 [低][Python] 全出力 `.wasm` / `.so`（標準・relaxed・shared・wasm64）のサイズとセクション構成を出力・予算検査する機能を `kernels/build.py` へ追加 — 未着手
    - [ ] T947.1.2 [低][WASM] `wasm-opt`（SIMD / relaxed SIMD / memory64 フラグ付き）の速度・サイズ効果ベンチを実施 — 未着手
    - [ ] T947.1.3 [低][WASM] `dylink.0` 非破壊・data セクション不在を維持した `wasm-opt` 安全適用を `kernels/build.py` へ組み込み — 未着手
  - [ ] T947.2 [低][WASM][テスト] `wasm64` 境界回帰と AssemblyScript パッチ契約テスト — 未着手
    - [ ] T947.2.1 [低][テスト] `>4 GiB` 仮想オフセット（`BigInt` ポインタ演算）での `mul_mat_vec` アドレス計算回帰テストを追加 — 未着手
    - [ ] T947.2.2 [低][テスト] `>4 GiB` 仮想オフセットでの `flash_attn`・`blocks` アドレス計算回帰テストを追加 — 未着手
    - [ ] T947.2.3 [低][テスト] AssemblyScript 更新時に `kernels/wasm64.ts` の `afterParse` / `afterCompile` パッチ破損を即検知する契約テストを追加 — 未着手
  - [ ] T947.3 [低][CI] ビルドサイズ予算・`wasm64` 回帰の CI 編入 — 未着手
    - [ ] T947.3.1 [低][CI] バイナリサイズ予算チェックを `tests.yml` へ編入 — 未着手
    - [ ] T947.3.2 [低][CI] `wasm64` 境界回帰・パッチ契約テストを `tests.yml` へ編入 — 未着手
    - [ ] T947.3.3 [低][記録] `wasm-opt` 適用前後のサイズ・主要カーネル速度比を記録 — 未着手
- [ ] T948 [中][UX][Python] ローカル `.gguf`／HF モデルフォルダのブラウザ直接読込（File System Access API）とカスタム HF ミラー対応 — 未着手
  - [ ] T948.1 [中][Python][UI] ローカル `.gguf` 単体／モデルフォルダ直接読込パイプライン — 未着手
    - [ ] T948.1.1 [中][UI] ファイルドロップ・`showDirectoryPicker`・`<input webkitdirectory>` フォールバックのローカル選択 UI を実装 — 未着手
    - [ ] T948.1.2 [中][Python] `src/python/convert/sources.py` へローカル File/Blob ストリームソースを追加 — 未着手
    - [ ] T948.1.3 [中][Worker] ローカル `.gguf`・HF フォルダを OPFS へ直接変換・保存する経路と進捗表示を実装 — 未着手
  - [ ] T948.2 [低][Python][設定] カスタム HF ミラー（`?hf_endpoint=` / 設定欄）と安全検証 — 未着手
    - [ ] T948.2.1 [低][Python] 許可スキーム（`https://`・`http://localhost`）検証付きのミラー URL 解決ロジックを Python 正本で実装 — 未着手
    - [ ] T948.2.2 [低][UI] `?hf_endpoint=` URL パラメータおよび設定欄のミラー指定 UI を追加 — 未着手
    - [ ] T948.2.3 [低][UI] ミラー利用中の出典バッジ表示と既定 HF へ戻すリセットボタンを追加 — 未着手
  - [ ] T948.3 [中][テスト] ローカル読込・ミラー URL 解決の回帰テスト — 未着手
    - [ ] T948.3.1 [中][テスト] ローカル `.gguf` 単体・分割 HF フォルダのストリーム変換を `pytest` で検証 — 未着手
    - [ ] T948.3.2 [低][テスト] ミラー URL 解決と不正スキーム（`javascript:`・`file:` 等）拒否を `pytest` で検証 — 未着手
    - [ ] T948.3.3 [中][テスト] ファイル選択→OPFS 変換→推論開始までの Playwright E2E テストを追加 — 未着手
- [ ] T949 [低][UX][Python] チャットメッセージの編集・再生成・会話分岐（ブランチ切替）とシステムプロンプトテンプレート集 — 未着手
  - [ ] T949.1 [低][Python] 会話ツリー（ブランチ）モデルとシリアライズの Python 正本実装 — 未着手
    - [ ] T949.1.1 [低][Python] 親子ノード ID を持つ会話分岐データ構造とアクティブパス復元を Python 正本で実装 — 未着手
    - [ ] T949.1.2 [低][Python] ブランチ切替時の Prefix KV 巻き戻し位置計算ロジックを実装 — 未着手
    - [ ] T949.1.3 [低][Python] 会話ツリーの JSON シリアライズ・旧フラット形式からの自動マイグレーションを実装 — 未着手
  - [ ] T949.2 [低][UI] 編集・再生成・ブランチ切替 UI とシステムプロンプトテンプレート管理 — 未着手
    - [ ] T949.2.1 [低][UI] メッセージ単位の編集・再生成ボタンをチャット UI へ追加 — 未着手
    - [ ] T949.2.2 [低][UI] 分岐ナビゲーション（`< 1/2 >`）とアクティブブランチ切替 UI を実装 — 未着手
    - [ ] T949.2.3 [低][UI] 翻訳・要約・コードレビュー等のシステムプロンプトテンプレート保存・切替 UI を追加 — 未着手
  - [ ] T949.3 [低][テスト] 会話分岐・テンプレート適用の単体・E2E テスト — 未着手
    - [ ] T949.3.1 [低][テスト] 分岐追加・編集・切替・旧形式マイグレーションの `pytest` 単体テストを追加 — 未着手
    - [ ] T949.3.2 [低][テスト] 編集再生成と `< 1/2 >` ブランチ切替の Playwright E2E を追加 — 未着手
    - [ ] T949.3.3 [低][テスト] システムプロンプトテンプレートの作成・切替・削除を E2E で検証 — 未着手
- [ ] T950 [低][API][埋め込み] 外部静的サイト埋め込み用 Web Component（`<pyodide-llm-chat>`）と `iframe` / `postMessage` 安全ブリッジ — 未着手
  - [ ] T950.1 [低][API] `<pyodide-llm-chat>` Web Component と Shadow DOM スタイル隔離 — 未着手
    - [ ] T950.1.1 [低][UI] 属性（`model`・`system-prompt`・`theme`・`max-tokens`）で設定できる軽量 `<pyodide-llm-chat>` Custom Element と Shadow DOM を実装 — 未着手
    - [ ] T950.1.2 [低][ビルド] 外部サイト向けの単一 ESM バンドル出力設定を整備 — 未着手
    - [ ] T950.1.3 [低][ドキュメント] 埋め込みサンプルページと導入ガイドを整備 — 未着手
  - [ ] T950.2 [低][セキュリティ] `iframe` + `postMessage` オリジン検証付き通信ブリッジ — 未着手
    - [ ] T950.2.1 [低][Python] `postMessage` の構造化メッセージ契約（要求・ストリーミング・中断・エラー）を Python 正本で定義 — 未着手
    - [ ] T950.2.2 [低][セキュリティ] 親ページが COI 非対応でも分離動作できるよう厳格な `event.origin` 検証付き `postMessage` ブリッジを実装 — 未着手
    - [ ] T950.2.3 [低][セキュリティ] 許可オリジンホワイトリスト設定と不正メッセージ破棄ハンドラを実装 — 未着手
  - [ ] T950.3 [低][テスト] 埋め込み Web Component・オリジン検証の E2E 検証 — 未着手
    - [ ] T950.3.1 [低][テスト] Shadow DOM 内のスタイル隔離と属性変更リアクティブ反映をテストで検証 — 未着手
    - [ ] T950.3.2 [低][テスト] 許可外オリジンからの `postMessage` 拒否を Playwright E2E で検証 — 未着手
    - [ ] T950.3.3 [低][テスト] クロスオリジン `iframe` 経由のストリーミング応答・中断を Playwright E2E で検証 — 未着手
- [ ] T951 [低][WebGPU][性能] WebGPU 共通 `GPUPipelineLayout` 共有と初回起動パイプライン並列コンパイル最適化（モバイルコールドスタート短縮） — 未着手
  - [ ] T951.1 [低][WebGPU] バインドグループレイアウト整理と共通 `GPUPipelineLayout` 導入 — 未着手
    - [ ] T951.1.1 [低][Python] 共通バインドグループ構成（重み・活性・uniform・KV）のレイアウト定義を Python 静的メタ表（`T969` 連携）で整理 — 未着手
    - [ ] T951.1.2 [低][WebGPU] `device.createPipelineLayout` の共有化を `src/runtime/gpu/` へ導入 — 未着手
    - [ ] T951.1.3 [低][WebGPU] 個別シェーダのバインドグループ番号整合と `layout: "auto"` 残存箇所の棚卸しを完了 — 未着手
  - [ ] T951.2 [低][WebGPU] `createComputePipelineAsync` 並列コンパイルと初期化時間計測 — 未着手
    - [ ] T951.2.1 [低][WebGPU] モデル起動時の `createComputePipelineAsync` 並列コンパイルキュー（同時実行数上限付き）を実装 — 未着手
    - [ ] T951.2.2 [低][WebGPU] コンパイル失敗時の部分エラー報告と CPU フォールバック整合を実装 — 未着手
    - [ ] T951.2.3 [低][ベンチマーク] GPU モデル起動時のシェーダコンパイル・パイプライン生成時間（ms）を計測・出力する指標を追加 — 未着手
  - [ ] T951.3 [低][CI][実機] パイプライン共有の数値一致とコールドスタート短縮実測 — 未着手
    - [ ] T951.3.1 [低][CI] Dawn CI で `createPipelineLayout` 共有後の全シェーダ数値一致を検証 — 未着手
    - [ ] T951.3.2 [低][テスト] 並列コンパイルキューの同時実行制御・エラー回復を単体テストで検証 — 未着手
    - [ ] T951.3.3 [低][実機] iPhone Safari・Android 実機でコールドスタート短縮効果（ms）を実測記録 — 未着手
- [ ] T952 [低][UI][品質] `src/styles/`（1,166 行・`picker.css` 893 行）の責務分割・Biome CSS リント編入・モバイル幅はみ出し回帰検証 — 未着手
  - [ ] T952.1 [低][UI][整理] `picker.css` の責務別分割と重複セレクタ整理 — 未着手
    - [ ] T952.1.1 [低][UI] `src/styles/picker.css`（893 行）から共通 CSS カスタムプロパティとベース規則を分離 — 未着手
    - [ ] T952.1.2 [低][UI] `picker.css` をカード・フィルタ・詳細パネル・モーダル別ファイルへ分割 — 未着手
    - [ ] T952.1.3 [低][UI] 4 CSS ファイル間の重複ルール・未使用セレクタを棚卸しし削除 — 未着手
  - [ ] T952.2 [低][CI] Biome CSS リント編入とテーマ整合整備 — 未着手
    - [ ] T952.2.1 [低][CI] `biome.json` に `src/styles/**/*.css` を追加し構文・重複プロパティ・未知単位を有効化 — 未着手
    - [ ] T952.2.2 [低][UI] Biome CSS 指摘を全件解消し `npm run lint` のグリーン通過を確認 — 未着手
    - [ ] T952.2.3 [低][UI] ダークモード／ライトモードのトークン対照表を整理しコントラスト不足箇所を修正 — 未着手
  - [ ] T952.3 [低][テスト] モバイル画面幅（375px / 390px）はみ出し・視認性回帰検証 — 未着手
    - [ ] T952.3.1 [低][テスト] チャット・モデルピッカー・`/benchmark/`・`/decide/` の 375px / 390px 幅で `scrollWidth <= clientWidth` を検証する Playwright テストを追加 — 未着手
    - [ ] T952.3.2 [低][テスト] ダークモード／ライトモード切替時のコントラスト比・視認性回帰チェックを追加 — 未着手
    - [ ] T952.3.3 [低][CI] モバイル幅はみ出し検証をブラウザ CI へ編入 — 未着手
- [ ] T957 [低][アーキテクチャ][推論] DeepSeek 系 Multi-Head Latent Attention（MLA）層の Python 変換・推論・圧縮 KV キャッシュ対応 — 未着手
  - [ ] T957.1 [低][Python] MLA 層定義・変換・NumPy 参照実装 — 未着手
    - [ ] T957.1.1 [低][Python] `schema/families.json` と `src/python/convert/families/deepseek_mla.py` に `kv_a_proj_with_mqa`・`kv_b_proj`・decoupled RoPE の変換を追加 — 未着手
    - [ ] T957.1.2 [低][Python] 圧縮潜在 KV キャッシュのメモリレイアウトと更新規則を `src/python/engine/mla.py` に定義 — 未着手
    - [ ] T957.1.3 [低][Python] decoupled RoPE＋潜在ベクトル展開による MLA 推論 NumPy 参照実装を完成 — 未着手
  - [ ] T957.2 [低][WASM][WebGPU] MLA 推論カーネル統合 — 未着手
    - [ ] T957.2.1 [低][WASM] 既存 WASM SIMD GEMV / FlashAttention カーネルへ MLA 低ランク投影経路を接続 — 未着手
    - [ ] T957.2.2 [低][WASM] WASM 側の圧縮潜在 KV 読み出し・展開パスを実装 — 未着手
    - [ ] T957.2.3 [低][WebGPU] WebGPU Attention パスへ MLA 圧縮 KV 読み出し対応を追加 — 未着手
  - [ ] T957.3 [低][テスト][ベンチマーク] MLA 数値一致と KV メモリ削減効果検証 — 未着手
    - [ ] T957.3.1 [低][テスト] 小規模ダミー MLA モデルでの変換→NumPy 参照数値一致 `pytest` を追加 — 未着手
    - [ ] T957.3.2 [低][テスト] WASM / WebGPU 経路の NumPy 参照対比数値一致テストを追加 — 未着手
    - [ ] T957.3.3 [低][ベンチマーク] 標準 GQA 対比の KV メモリ削減率を自動計測し記録 — 未着手
- [ ] T958 [低][音声][Python] 完全オフライン音声文字起こし（Whisper / Moonshine Encoder-Decoder ASR）の Python 変換・推論・字幕生成対応 — 未着手
  - [ ] T958.1 [低][Python] Whisper / Moonshine 変換器と Encoder-Decoder ASR 推論エンジン — 未着手
    - [ ] T958.1.1 [低][Python] Whisper / Moonshine 重み変換器（`convert/families/whisper.py`）と対数メル入力前処理を実装 — 未着手
    - [ ] T958.1.2 [低][Python] Audio Encoder と Cross-Attention Decoder の推論本体を `src/python/engine/asr.py` に実装 — 未着手
    - [ ] T958.1.3 [低][Python] タイムスタンプトークン復号と `.srt`/`.vtt` セグメント整形を実装 — 未着手
  - [ ] T958.2 [低][UX] ブラウザ録音・音声ファイル文字起こしと `.srt`/`.vtt` 書き出し — 未着手
    - [ ] T958.2.1 [低][UI] 音声ファイルドロップ／マイク録音からオフライン文字起こしを実行する UI を実装 — 未着手
    - [ ] T958.2.2 [低][UI] タイムスタンプ付きテキスト表示と `.srt`/`.vtt` 字幕ダウンロードを実装 — 未着手
    - [ ] T958.2.3 [低][連携] 生成した `.srt`/`.vtt` を `T955`（構造化ドキュメント翻訳）へ直接引き渡す連携導線を追加 — 未着手
  - [ ] T958.3 [低][テスト] ASR 変換・タイムスタンプ精度・字幕連携の検証 — 未着手
    - [ ] T958.3.1 [低][テスト] 合成音声／短尺フィクスチャでの文字起こし・タイムスタンプ復号を `pytest` で検証 — 未着手
    - [ ] T958.3.2 [低][テスト] 生成された `.srt`/`.vtt` 形式の構文妥当性と時間単調増加を `pytest` で検証 — 未着手
    - [ ] T958.3.3 [低][テスト] 音声投入→字幕生成→`T955` 引き渡しフローの統合テストを追加 — 未着手
- [ ] T960 [低][アーキテクチャ][Python] Llama 4（iRoPE・Chunked Attention・MoE Shared Expert）の Python 変換・推論対応 — 未着手
  - [ ] T960.1 [低][Python] Llama 4 スキーマ登録と変換器実装 — 未着手
    - [ ] T960.1.1 [低][Python] `schema/families.json` に `llama4_text` 家族定義と iRoPE / Chunked Attention メタ項目を追加 — 未着手
    - [ ] T960.1.2 [低][Python] `src/python/convert/families/llama4.py` に NoPE 層フラグ・Chunked Local Attention 重み変換を実装 — 未着手
    - [ ] T960.1.3 [低][Python] Shared Expert + Routed MoE 重み変換とテンソル配置を実装 — 未着手
  - [ ] T960.2 [低][Python] Llama 4 推論経路（NoPE・温度スケーリング・Shared MoE）実装 — 未着手
    - [ ] T960.2.1 [低][Python] `engine/layers.py` へ NoPE 層（RoPE バイパス）と長文温度スケーリング Attention を実装 — 未着手
    - [ ] T960.2.2 [低][Python] Chunked Local Attention マスク処理を `engine/layers.py` へ実装 — 未着手
    - [ ] T960.2.3 [低][Python] Shared Expert と Routed MoE 出力の合算経路を実装 — 未着手
  - [ ] T960.3 [低][テスト][ドキュメント] 合成 Llama 4 チェックポイント検証と対応表更新 — 未着手
    - [ ] T960.3.1 [低][テスト] 小規模合成 Llama 4 チェックポイントによる変換→NumPy 推論 `pytest` を追加 — 未着手
    - [ ] T960.3.2 [低][テスト] WASM / WebGPU 推論の数値一致契約テストを追加 — 未着手
    - [ ] T960.3.3 [低][ドキュメント] `docs/notes/adding/family.md` と対応家族表を最新化 — 未着手
- [ ] T961 [低][アーキテクチャ][Python] 定数メモリ RNN アーキテクチャ（RWKV-7 Goose）の Python 変換・推論対応 — 未着手
  - [ ] T961.1 [低][Python] RWKV-7 変換器と状態遷移 NumPy 参照実装 — 未着手
    - [ ] T961.1.1 [低][Python] `schema/families.json` と `src/python/convert/families/rwkv7.py` に RWKV-7 重み変換・状態レイアウト定義を追加 — 未着手
    - [ ] T961.1.2 [低][Python] 時間混合（Generalized Delta Rule 状態更新）を `src/python/engine/rwkv7.py` に実装 — 未着手
    - [ ] T961.1.3 [低][Python] チャネル混合と定数サイズ状態保持クラスを `src/python/engine/rwkv7.py` に実装 — 未着手
  - [ ] T961.2 [低][WASM] 状態更新カーネル統合とランタイム接続 — 未着手
    - [ ] T961.2.1 [低][WASM] `kernels/kernel/stateful.ts` の状態更新カーネルへ RWKV-7 時間混合ステップを統合 — 未着手
    - [ ] T961.2.2 [低][ランタイム] 状態サイズ $O(1)$ モデル向けのメモリ見積もりと非巻き戻し判定をランタイムへ結線 — 未着手
    - [ ] T961.2.3 [低][Python] RWKV-7 状態スナップショットの保存・復元フックを整備 — 未着手
  - [ ] T961.3 [低][テスト][ベンチマーク] 数値一致・長文定数メモリ検証と計測 — 未着手
    - [ ] T961.3.1 [低][テスト] 小規模ダミー RWKV-7 モデルの変換→NumPy / WASM 参照数値一致 `pytest` を追加 — 未着手
    - [ ] T961.3.2 [低][テスト] 4,096 トークン超の連続生成で追加 KV メモリ増加が 0 であることを自動検証 — 未着手
    - [ ] T961.3.3 [低][ベンチマーク] 長文生成時の定数メモリ・tok/s 推移を計測し Transformer 系と比較記録 — 未着手
- [ ] T962 [低][Python][量子化] Python 正本による重要度行列（`imatrix`）キャリブレーション量子化 — 未着手
  - [ ] T962.1 [低][Python] キャリブレーション活性統計収集と `imatrix` パーサ — 未着手
    - [ ] T962.1.1 [低][Python] キャリブレーションコーパスから各線形層入力の二乗平均（$E[x^2]$）を集計・保存する `scripts/calc_imatrix.py` を実装 — 未着手
    - [ ] T962.1.2 [低][Python] `llama.cpp` 互換 `.imatrix` バイナリの読み込みパーサを実装 — 未着手
    - [ ] T962.1.3 [低][Python] レイヤー名マッピング・欠損層フォールバックの安全ハンドリングを実装 — 未着手
  - [ ] T962.2 [低][Python] `imatrix` 重み付き量子化パイプライン組み込み — 未着手
    - [ ] T962.2.1 [低][Python] `src/python/convert/superblocks.py` に重要度重み付きスケール最適化（Q4_K / int6）を追加 — 未着手
    - [ ] T962.2.2 [低][Python] 3 値・1-bit 量子化パスへ `imatrix` 重み付き閾値探索オプションを追加 — 未着手
    - [ ] T962.2.3 [低][Python] `scripts/quantize.py` へ `--imatrix <path>` CLI オプションを結線 — 未着手
  - [ ] T962.3 [低][テスト][評価] `imatrix` 整合テストと品質改善計測 — 未着手
    - [ ] T962.3.1 [低][テスト] 合成アクティベーションとダミー `.imatrix` バイナリの読込・集計 `pytest` を追加 — 未着手
    - [ ] T962.3.2 [低][テスト] `imatrix` 重み適用後の量子化・逆量子化整合とエラー削減を `pytest` で検証 — 未着手
    - [ ] T962.3.3 [低][評価] `T923` 品質回帰ベンチで `imatrix` 有無の Perplexity・日本語タスク改善幅を計測・記録 — 未着手
- [ ] T963 [低][Python][検索] ローカル RAG 精度向上（Python BM25＋ベクトル Hybrid 検索 RRF と軽量 Cross-Encoder Reranker） — 未着手
  - [ ] T963.1 [低][Python] Python BM25 インデックスと Reciprocal Rank Fusion（RRF） — 未着手
    - [ ] T963.1.1 [低][Python] 日本語文字 N-gram・英語空白トークン対応の軽量 BM25 検索器を `src/python/engine/rag_hybrid.py` に実装 — 未着手
    - [ ] T963.1.2 [低][Python] BM25 と密ベクトル検索の Reciprocal Rank Fusion（RRF）統合ロジックを実装 — 未着手
    - [ ] T963.1.3 [低][Python] 固有名詞ブースト・重みパラメータ（`alpha` / `k`）調整 API を整備 — 未着手
  - [ ] T963.2 [低][Python][UI] 軽量 Cross-Encoder Reranker 対応と検索モード切替 UI — 未着手
    - [ ] T963.2.1 [低][Python] 軽量 Cross-Encoder Reranker（`bge-reranker` / `jina-reranker` 系）のスコア算出を Python で実装 — 未着手
    - [ ] T963.2.2 [低][Python] 上位 K 件再順位付けパイプラインと遅延予算（上限件数）制御を実装 — 未着手
    - [ ] T963.2.3 [低][UI] RAG 設定で「ベクトルのみ / Hybrid (BM25+Vector) / Reranker 有効」を切替可能にする — 未着手
  - [ ] T963.3 [低][テスト] Hybrid 検索・Reranker 精度と遅延の検証 — 未着手
    - [ ] T963.3.1 [低][テスト] 日本語・英語混在文書セットで単一ベクトル検索対比の MRR / Recall@5 向上を `pytest` で検証 — 未着手
    - [ ] T963.3.2 [低][テスト] Reranker 有効時の順位改善とスコア単調性を `pytest` で検証 — 未着手
    - [ ] T963.3.3 [低][ベンチマーク] チャンク数別（100 / 1,000 件）の BM25・RRF・Reranker レイテンシを計測 — 未着手
- [ ] T964 [低][Python][エコシステム] Model Context Protocol（MCP）連携（ローカル推論・翻訳の MCP サーバ公開と CLI 側 MCP ツール接続） — 未着手
  - [ ] T964.1 [低][Python] `pyodide-llm` ローカル MCP サーバ（stdio）実装 — 未着手
    - [ ] T964.1.1 [低][Python] JSON-RPC 2.0 over stdio の軽量 MCP サーバ骨格（`python -m pyodide_llm.mcp`）を実装 — 未着手
    - [ ] T964.1.2 [低][Python] `generate`・`translate`・`embed`・`decide` を MCP ツールおよび入力 JSON Schema として登録 — 未着手
    - [ ] T964.1.3 [低][Python] キャンセル通知・構造化エラーコード返却を MCP サーバへ実装 — 未着手
  - [ ] T964.2 [低][Python] CLI 側からの外部 MCP ツールサーバ接続 — 未着手
    - [ ] T964.2.1 [低][Python] 外部 MCP サーバ（stdio サブプロセス）への接続・ライフサイクル管理クライアントを実装 — 未着手
    - [ ] T964.2.2 [低][Python] 外部 MCP ツール一覧を `T944`（Tool Calling）スキーマへ変換・ディスパッチするアダプタを実装 — 未着手
    - [ ] T964.2.3 [低][セキュリティ] 許可ツールホワイトリストと実行前確認オプションを CLI 側クライアントへ実装 — 未着手
  - [ ] T964.3 [低][テスト][ドキュメント] MCP 契約検証と導入ドキュメント整備 — 未着手
    - [ ] T964.3.1 [低][テスト] MCP `initialize` / `tools/list` / `tools/call` 往復の `pytest` 契約テストを追加 — 未着手
    - [ ] T964.3.2 [低][テスト] モック MCP サーバを用いた CLI 側ツール呼び出し往復・タイムアウト処理を `pytest` で検証 — 未着手
    - [ ] T964.3.3 [低][ドキュメント] MCP 連携設定例とセキュリティ境界（許可ツール明示）をドキュメント化 — 未着手
- [ ] T965 [低][信頼性][サポート] プライバシー保護付き 1 クリック診断レポート（端末・WebGPU・OPFS・エラーログ JSON）書き出し — 未着手
  - [ ] T965.1 [低][Python][ランタイム] 匿名化診断スキーマ定義とリングバッファ収集 — 未着手
    - [ ] T965.1.1 [低][Python] 診断 JSON スキーマ（UA・COI・WASM・WebGPU limits・OPFS・モデル ID・直近エラー 50 件）を Python 正本で定義 — 未着手
    - [ ] T965.1.2 [低][Python] プロンプト本文・HF トークン・ローカルパスを自動除外／マスクする匿名化フィルタを実装 — 未着手
    - [ ] T965.1.3 [低][ランタイム] Worker／UI の非致命エラーと初期化タイムラインを軽量リングバッファへ記録 — 未着手
  - [ ] T965.2 [低][UI] 1 クリックコピー／JSON ダウンロード UI 実装 — 未着手
    - [ ] T965.2.1 [低][UI] 設定パネルに「診断レポートをコピー」・「JSON 保存」ボタンを追加 — 未着手
    - [ ] T965.2.2 [低][UI] 致命エラーバナーへ診断レポート採取ショートカットとプレビュー確認モーダルを追加 — 未着手
    - [ ] T965.2.3 [低][UI] 匿名化対象（会話本文・トークン除外済み）の明示説明ラベルを併記 — 未着手
  - [ ] T965.3 [低][テスト] 個人情報非混入と採取フローの回帰検証 — 未着手
    - [ ] T965.3.1 [低][テスト] 匿名化フィルタがユーザー発話・`hf_...` トークン・ローカルパスを完全除去することを `pytest` で検証 — 未着手
    - [ ] T965.3.2 [低][テスト] リングバッファ上限超過時の FIFO 破棄とメモリ上限遵守を単体テストで検証 — 未着手
    - [ ] T965.3.3 [低][テスト] エラー発生→リングバッファ採取→匿名化→JSON 出力の E2E 検証を追加 — 未着手
- [ ] T966 [終盤][Python優先][設計] 全コードベース棚卸し・Python／WASM・WGSL・TS 境界明文化とドキュメント整合 — 未着手
  - [ ] T966.1 [終盤][監査] 全 TS ファイルのホットパス／非ホットパス分類と境界明文化 — 未着手
    - [ ] T966.1.1 [終盤][監査] `src/`・`scripts/`・`tests/` の全 TS ファイルと `src/python/` の重複・速度影響一覧を作成 — 未着手
    - [ ] T966.1.2 [終盤][設計] Python 正本領域と WASM/WGSL/最小 TS 領域の境界ルールを `AGENTS.md`・`docs/architecture.md` へ明文化 — 未着手
    - [ ] T966.1.3 [終盤][テスト] 境界ルール違反（重複非ホットパス TS 新設）を検知する静的チェック仕様を策定 — 未着手
  - [ ] T966.2 [終盤][Python] `/decide/` ロジックの `decide.py` 正本化 — 未着手
    - [ ] T966.2.1 [終盤][Python] `src/page/decide.tsx`（198 行）のプロンプト構築・結果パース・検証ロジックを `src/python/engine/decide.py` 正本へ移行 — 未着手
    - [ ] T966.2.2 [終盤][整理] `src/page/decide.tsx` を純粋な描画専用コンポーネントへ縮退 — 未着手
    - [ ] T966.2.3 [終盤][テスト] `decide.py` 単体 `pytest` と `/decide/` UI 契約テストの通過を確認 — 未着手
  - [ ] T966.3 [終盤][ドキュメント] 方針整合・境界チェック導入 — 未着手
    - [ ] T966.3.1 [終盤][ドキュメント] `README.md`・`docs/architecture.md` の「Pyodide-zero」前提表現を Python 優先方針へ整合更新 — 未着手
    - [ ] T966.3.2 [終盤][ドキュメント] `docs/performance.md`・`docs/webgpu.md` の前提表現を Python 優先方針へ整合更新 — 未着手
    - [ ] T966.3.3 [終盤][CI] 境界ルール違反検知チェックを `pytest` / CI へ編入 — 未着手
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
    - [ ] T972.2.3 [終盤][整理] `src/benchmark/` の TS 層を DOM イベント受信と Python 計画実行ディスパッチのみへ縮退 — 未着手
  - [ ] T972.3 [終盤][テスト] 3 モードベンチマーク出力一致・回帰検証 — 未着手
    - [ ] T972.3.1 [終盤][テスト] `src/python/benchmark/` の計画生成・速度比算出・合否判定を `pytest` で検証 — 未着手
    - [ ] T972.3.2 [終盤][テスト] `/benchmark/?run=quick`・`standard`・`full` の出力 JSON スキーマ完全一致を確認 — 未着手
    - [ ] T972.3.3 [終盤][テスト] ブラウザ E2E でセクション完走・進捗更新・コピー出力の回帰なしを確認 — 未着手
- [ ] T973 [終盤][Python][ストレージ] OPFS/Cache メタ管理・配置戦略・ソース解決・エラー分類（`src/runtime/kept/` 666 行・`worker/sources.ts` 342 行・`failure.ts` 等）の Python 正本化 — 未着手
  - [ ] T973.1 [終盤][Python] OPFS / CacheStorage メタデータ・配置・失効判定の Python 化 — 未着手
    - [ ] T973.1.1 [終盤][Python] OPFS マニフェスト索引・キャッシュ鍵・容量配分ロジックを `src/python/engine/storage_plan.py` へ集約 — 未着手
    - [ ] T973.1.2 [終盤][Python] バージョン失効・GC 候補選定ロジックを Python 正本へ集約 — 未着手
    - [ ] T973.1.3 [終盤][整理] `src/runtime/kept/*.ts` を OPFS / CacheStorage ブラウザハンドル I/O のみの薄いグルーへ縮小 — 未着手
  - [ ] T973.2 [終盤][Python] ソース URL 解決・エラー分類（`worker/sources.ts`・`failure.ts`・`updated.ts`）の Python 化 — 未着手
    - [ ] T973.2.1 [終盤][Python] `worker/sources.ts` の HF リポジトリ解決・ファイルリスト生成を Python 正本へ移行 — 未着手
    - [ ] T973.2.2 [終盤][Python] `failure.ts` の HTTP エラー／OOM 原因分類メッセージを Python 正本へ移行 — 未着手
    - [ ] T973.2.3 [終盤][Python] `updated.ts` の版比較・キャッシュ鮮度判定を Python 正本へ移行 — 未着手
  - [ ] T973.3 [終盤][テスト] ストレージ計画・ソース解決の回帰検証 — 未着手
    - [ ] T973.3.1 [終盤][テスト] `storage_plan.py` のキャッシュ鍵・失効判定・GC 選定を `pytest` で検証 — 未着手
    - [ ] T973.3.2 [終盤][テスト] HF URL 解決・エラー分類メッセージの `pytest` 単体テストを追加 — 未着手
    - [ ] T973.3.3 [終盤][テスト] `kept-check`・`updated-check`・`sources` 契約テストを Python 構成へ整合化 — 未着手
- [ ] T974 [終盤][Python][テスト] ベンチマーク・評価テストハーネス（`tests/bench/` 36 本 5,368 行・`tests/eval/` TS/SH 183 行）の `pytest` 統一 — 未着手
  - [ ] T974.1 [終盤][Python] `tests/bench/` 計画・表検証系の `pytest` 移行 — 未着手
    - [ ] T974.1.1 [終盤][Python] `tests/bench/` のテーブル整形・セクション出力検証（`sections.ts`・`summary.ts`・`warnings.ts`）を `pytest` へ移行 — 未着手
    - [ ] T974.1.2 [終盤][Python] デバイス計画・`gpuplan.ts`・`bench-info-check.ts`・`bench-features-check.ts` を `pytest` へ移行 — 未着手
    - [ ] T974.1.3 [終盤][整理] 移行済み計画・表検証 TS テストを削除し `pytest` 通過を確認 — 未着手
  - [ ] T974.2 [終盤][Python] `tests/bench/` カーネル計測ラッパと `tests/eval/` の Python 統一 — 未着手
    - [ ] T974.2.1 [終盤][Python] カーネル計測ラッパ（`saluki-kernel-bench`・`ternary-bench`・`sample-bench` 等）の集計・判定を Python へ移行 — 未着手
    - [ ] T974.2.2 [終盤][Python] `tests/eval/` の `perplexity.ts`・`document_measure.ts` を Python 評価モジュールへ統合 — 未着手
    - [ ] T974.2.3 [終盤][Python] `wllama_native.sh`・`wllama_flags.sh` を Python ラッパへ置換 — 未着手
  - [ ] T974.3 [終盤][CI][整理] 旧 TS/SH 撤去と CI / Makefile 切替 — 未着手
    - [ ] T974.3.1 [終盤][整理] 移行完了した `tests/bench/`・`tests/eval/` 旧 TS/SH ファイルを削除 — 未着手
    - [ ] T974.3.2 [終盤][CI] `Makefile`・`package.json`・CI ワークフローを `pytest` 呼び出しへ切替 — 未着手
    - [ ] T974.3.3 [終盤][テスト] 移行前後でベンチ・評価カバレッジの欠落がないことを確認 — 未着手
- [ ] T975 [終盤][Python][E2E] ブラウザ E2E・GPU 検算ハーネス・共通テストライブラリ（`tests/browser/`・`tests/page/`・`tests/gpu-check/`・`tests/lib/` 計 66 本 9,497 行）の Python 移行 — 未着手
  - [ ] T975.1 [終盤][Python] `tests/lib/`（27 本 1,971 行）と `tests/gpu-check/`（11 本 2,517 行）の Python 統一 — 未着手
    - [ ] T975.1.1 [終盤][Python] `tests/lib/` の静的サーバ・スクリーンショット・待機・進行監視ヘルパを `tests/lib/*.py` へ統合 — 未着手
    - [ ] T975.1.2 [終盤][Python] `tests/gpu-check/` の参照モデル・合否判定（`reference.ts`・`verdicts.ts`・`models.ts`）を Python へ移行 — 未着手
    - [ ] T975.1.3 [終盤][テスト] 移行した Python ヘルパ・検算ロジックの単体テスト通過と重複 TS 削除を確認 — 未着手
  - [ ] T975.2 [終盤][Python] `tests/browser/`（17 本 2,902 行）と `tests/page/`（11 本 2,107 行）の Playwright Python 化 — 未着手
    - [ ] T975.2.1 [終盤][Python] `tests/browser/`（`e2e.ts`・`updated-in-browser.ts` 等 17 本）を `pytest` + Playwright Python へ段階移行 — 未着手
    - [ ] T975.2.2 [終盤][Python] `tests/page/`（`page-27b*.ts` 等 11 本）を Playwright Python へ移行 — 未着手
    - [ ] T975.2.3 [終盤][整理] 移行済みの旧 TS/SH ブラウザテストを削除し重複フィクスチャを整理 — 未着手
  - [ ] T975.3 [終盤][CI] Playwright Python CI 切替と 3 ブラウザ回帰確認 — 未着手
    - [ ] T975.3.1 [終盤][CI] `browsers.yml`・`gpu-prompt.yml` 等のブラウザ E2E ワークフローを `pytest-playwright` ランナーへ切替 — 未着手
    - [ ] T975.3.2 [終盤][CI] Chromium・Firefox・WebKit 3 ブラウザでの E2E グリーン通過を確認 — 未着手
    - [ ] T975.3.3 [終盤][ドキュメント] `docs/agents/verification.md` の E2E 実行手順を Playwright Python へ更新 — 未着手
- [ ] T976 [終盤][Python][テスト] ランタイム・GPU・Worker・Fakes テスト群（`tests/runtime/`・`tests/gpu/`・`tests/worker/`・`tests/fakes/`・`tests/unchanged/` 等 116 本約 22,746 行）の `pytest` 移行 — 未着手
  - [ ] T976.1 [終盤][Python] `tests/fakes/`（1,094 行）・`tests/runtime/`（7,257 行）の `pytest` 化 — 未着手
    - [ ] T976.1.1 [終盤][Python] `tests/fakes/`（`gpu-answers`・`gpu-model`・`gpu-plans`・`webgpu`）のフェイク定義を Python フィクスチャへ移行 — 未着手
    - [ ] T976.1.2 [終盤][Python] `tests/runtime/` のうち Python 化済みロジック検証を `pytest` へ段階移行 — 未着手
    - [ ] T976.1.3 [終盤][整理] 移行完了した `tests/fakes/`・`tests/runtime/` 重複 TS テストを削除 — 未着手
  - [ ] T976.2 [終盤][Python] `tests/worker/`（4,005 行）・`tests/worker-sink/`（925 行）の `pytest` 化 — 未着手
    - [ ] T976.2.1 [終盤][Python] `tests/worker/` の状態機械・ロード計画・変換進行テストを `pytest` へ移行 — 未着手
    - [ ] T976.2.2 [終盤][Python] `tests/worker-sink/` のストリーム・シンク出力検証を `pytest` へ移行 — 未着手
    - [ ] T976.2.3 [終盤][整理] Worker 接着固有の最小 TS 契約テストのみ残し重複 TS テストを削除 — 未着手
  - [ ] T976.3 [終盤][Python] `tests/gpu/`・`gpu-part/`・`gpu-default/`・`unchanged/`・`page-parts/`（計 9,465 行）の整理と `pytest` 化 — 未着手
    - [ ] T976.3.1 [終盤][Python] 適合判定・選択・トークン計画（`tests/gpu/`・`gpu-part/`・`gpu-default/`）を `pytest` へ移行 — 未着手
    - [ ] T976.3.2 [終盤][Python] 回帰不変（`tests/unchanged/`）・ページ部分試験（`tests/page-parts/`）を `pytest` へ移行 — 未着手
    - [ ] T976.3.3 [終盤][テスト] WebGPU コマンドエンコード直結の最小 TS テストのみ残し全テスト実行時間短縮を確認 — 未着手
- [ ] T977 [終盤][Python][テスト] スモーク・カーネル参照検証・ツリー検査（`tests/smoke/`・`tests/kernels/`・`tests/kernels-browser/`・`tests/tree.ts` 計 33 本約 7,951 行）の Python 参照正本化 — 未着手
  - [ ] T977.1 [終盤][Python] `tests/tree.ts`・`tests/types.ts`・`tests/smoke/` の Python 統一 — 未着手
    - [ ] T977.1.1 [終盤][Python] `tests/tree.ts` を `tests/tree.py` へ一本化し重複ツリー検査コードを削除 — 未着手
    - [ ] T977.1.2 [終盤][Python] `tests/smoke/`（`core.ts`・`options.ts`・`kernels.ts` 1,433 行）の期待値・シナリオ検証を Python スモークテストへ移行 — 未着手
    - [ ] T977.1.3 [終盤][テスト] 移行後のスモーク・ツリー検査が CI で完全再現することを確認 — 未着手
  - [ ] T977.2 [終盤][Python] `tests/kernels/`（5,194 行）・`tests/kernels-browser/`（1,003 行）の参照計算 Python 正本化 — 未着手
    - [ ] T977.2.1 [終盤][Python] `ternary-forms.ts`・`nextgen-gpu-check.ts` 等の参照数学・テストベクタ生成を Python（NumPy）へ集約 — 未着手
    - [ ] T977.2.2 [終盤][整理] WASM バイナリ実行のみ薄いランナーへ分離し重複 TS 参照計算を削除 — 未着手
    - [ ] T977.2.3 [終盤][Python] ブラウザ側カーネル検証（`tests/kernels-browser/`）の期待値照合を Python へ統一 — 未着手
  - [ ] T977.3 [終盤][CI][テスト] 全カーネル数値照合・CI 統合確認 — 未着手
    - [ ] T977.3.1 [終盤][テスト] `pytest` で全カーネル（Q8_0・Q4_K・MXFP4・3 値・FlashAttention）の数値照合通過を確認 — 未着手
    - [ ] T977.3.2 [終盤][CI] `tests.yml` のカーネル検証ジョブを Python 正本ランナーへ切替 — 未着手
    - [ ] T977.3.3 [終盤][整理] 旧 TS 参照計算・重複ヘルパを完全撤去 — 未着手
- [ ] T978 [終盤][Python][UI] UI 状態・ピッカー検索フィルタ・ストリーム状態還元・Markdown 前処理（`src/page/` 残余非描画ロジック約 1,426 行）の Python 正本化 — 未着手
  - [ ] T978.1 [終盤][Python] モデルピッカー検索・フィルタ・互換スコア計算の Python 化 — 未着手
    - [ ] T978.1.1 [終盤][Python] 237 モデルの検索・絞り込み・ソート・互換判定ロジックを `src/python/ui/picker.py` へ移行 — 未着手
    - [ ] T978.1.2 [終盤][整理] `ModelPicker.tsx`・`ModelPickerFilters.tsx`・`picker-state.ts` を Python 計算結果の描画のみへ簡素化 — 未着手
    - [ ] T978.1.3 [終盤][整理] `choose.ts`・`list.ts` の選択ロジックを Python 側へ寄せ薄い状態バインドへ縮小 — 未着手
  - [ ] T978.2 [終盤][Python] ストリームイベント還元・Markdown/数式前処理の Python 化 — 未着手
    - [ ] T978.2.1 [終盤][Python] `receiver.ts`・`remembered.ts` のストリームメッセージ状態還元を Python へ移行 — 未着手
    - [ ] T978.2.2 [終盤][Python] `markdown.ts`・`markdown-enhance.ts` のコードブロック／数式前処理を Python へ移行 — 未着手
    - [ ] T978.2.3 [終盤][整理] DOM 挿入・イベント登録のみ TS 側へ残し非 DOM 変換コードを撤去 — 未着手
  - [ ] T978.3 [終盤][テスト] UI 状態還元・ピッカー検索・XSS 境界の検証 — 未着手
    - [ ] T978.3.1 [終盤][テスト] `pytest` で 237 モデル検索・絞り込み・ソートの決定論的単体テストを追加 — 未着手
    - [ ] T978.3.2 [終盤][テスト] `pytest` でストリーム状態遷移・Markdown 前処理・XSS 境界を検証 — 未着手
    - [ ] T978.3.3 [終盤][テスト] ピッカー UI 契約テスト・チャット E2E の通過を確認 — 未着手
- [ ] T979 [終盤][Python][WebGPU] `src/runtime/gpu/` ロード時バッファ配置・Vision パッチ計画・アダプタ能力判定（非実行部約 1,410 行）の Python 計画正本化 — 未着手
  - [ ] T979.1 [終盤][Python] GPU 重みバッファレイアウトとアダプタ能力判定の Python 化 — 未着手
    - [ ] T979.1.1 [終盤][Python] `gpu/weights.ts` のバッファ分割・256B アラインメント・オフセット表生成を Python へ移行 — 未着手
    - [ ] T979.1.2 [終盤][Python] `gpu/device.ts` のアダプタ能力・上限分類ロジックを Python へ移行 — 未着手
    - [ ] T979.1.3 [終盤][整理] TS 側 `gpu/weights.ts`・`gpu/device.ts` を Python 計画表に従う `createBuffer` / `writeBuffer` 実行のみへ縮退 — 未着手
  - [ ] T979.2 [終盤][Python] `gpu/vision.ts` の Vision パッチ計画・タイル配置計算の Python 化 — 未着手
    - [ ] T979.2.1 [終盤][Python] `gpu/vision.ts` の画像グリッド分割・パッチ位置埋め込み計画を `src/python/engine/mmproj.py` へ集約 — 未着手
    - [ ] T979.2.2 [終盤][Python] タイル別バッファオフセットと作業量見積もりを Python 計画表へ出力 — 未着手
    - [ ] T979.2.3 [終盤][整理] TS 側 `gpu/vision.ts` を計画表に基づくテクスチャ／バッファ転送とシェーダ起動のみへ簡素化 — 未着手
  - [ ] T979.3 [終盤][テスト][CI] GPU 計画表の整合性と Dawn 数値一致確認 — 未着手
    - [ ] T979.3.1 [終盤][テスト] 256B アラインメント・上限境界・Vision グリッド分割の `pytest` 単体テストを追加 — 未着手
    - [ ] T979.3.2 [終盤][CI] Dawn CI で Python 計画表駆動の重みロード・Vision 推論出力一致を検証 — 未着手
    - [ ] T979.3.3 [終盤][テスト] iPhone Safari 模擬上限（`maxBufferSize=683 MiB`）での分割計画回帰を検証 — 未着手
- [ ] T980 [終盤][Python][ビルド] ビルド前処理・資産マニフェスト・タスクランナー（`vite.config.ts` 170 行内生成部・`Makefile`・`package.json`）の Python 統合オーケストレータ化 — 未着手
  - [ ] T980.1 [終盤][Python] `vite.config.ts` 前処理ロジックの Python 抽出 — 未着手
    - [ ] T980.1.1 [終盤][Python] `python_archive`・カタログ分割・WGSL バンドル・資産マニフェスト生成を `scripts/build_assets.py` へ統合 — 未着手
    - [ ] T980.1.2 [終盤][整理] `vite.config.ts` から `./src/models.ts`・`./src/page/folder.ts` 直接参照を排し Python 生成マニフェスト読込へ切替 — 未着手
    - [ ] T980.1.3 [終盤][整理] `vite.config.ts` のカスタムプラグインを最小限の静的マニフェスト注入のみへ縮退 — 未着手
  - [ ] T980.2 [終盤][Python][CI] 開発・検証タスクランナーの Python 統一 — 未着手
    - [ ] T980.2.1 [終盤][Python] `codegen`・`lint`・`types`・`contracts`・`build` を一括／部分実行できる Python CLI（`scripts/dev.py`）を整備 — 未着手
    - [ ] T980.2.2 [終盤][整理] `Makefile` のターゲットを `scripts/dev.py` 呼び出しへ簡素化 — 未着手
    - [ ] T980.2.3 [終盤][整理] `package.json` の複合スクリプトを `scripts/dev.py` 呼び出しへ統一 — 未着手
  - [ ] T980.3 [終盤][テスト] ビルド決定論性・監視リビルド・CI 再現検証 — 未着手
    - [ ] T980.3.1 [終盤][テスト] `scripts/build_assets.py` の決定論的出力と差分ゼロを `pytest` で検証 — 未着手
    - [ ] T980.3.2 [終盤][テスト] 開発サーバのファイル監視リビルドと本番 `npm run build` 成果物一致を確認 — 未着手
    - [ ] T980.3.3 [終盤][CI] `dist-check` と全 CI ワークフローでの通過を確認 — 未着手
- [ ] T981 [終盤][Python][Worker] ダウンロードジョブ計画・Range 分割・Worker ロード状態機械・計測集計（`jobs.ts` 525 行・`worker/` 残余 8 本約 900 行）の Python 正本化 — 未着手
  - [ ] T981.1 [終盤][Python] `src/runtime/jobs.ts`（525 行）・`worker/ranges.ts`（198 行）のダウンロード計画 Python 化 — 未着手
    - [ ] T981.1.1 [終盤][Python] `jobs.ts`・`ranges.ts` の Range チャンク分割・並列度決定を `src/python/engine/download_plan.py` へ移行 — 未着手
    - [ ] T981.1.2 [終盤][Python] リトライバックオフ・進捗率算出ロジックを `download_plan.py` へ集約 — 未着手
    - [ ] T981.1.3 [終盤][整理] TS 側 `jobs.ts`・`ranges.ts` を `fetch` 実行とストリーム転送のみの薄いランナーへ縮小 — 未着手
  - [ ] T981.2 [終盤][Python] Worker ロード状態機械・計測・鮮度判定（`load.ts`・`timing.ts`・`translate.ts`・`request.ts`・`loaded.ts`・`head.ts`・`outdated.ts`）の Python 化 — 未着手
    - [ ] T981.2.1 [終盤][Python] `load.ts`・`loaded.ts`・`request.ts`・`translate.ts` のモデルロード状態機械を Python 正本へ集約 — 未着手
    - [ ] T981.2.2 [終盤][Python] `head.ts`・`outdated.ts` のキャッシュ鮮度判定を Python 正本へ集約 — 未着手
    - [ ] T981.2.3 [終盤][Python] `timing.ts` の区間計測集計・サマリ整形を Python 正本へ集約 — 未着手
  - [ ] T981.3 [終盤][テスト] ダウンロード計画・Worker 状態機械の回帰検証 — 未着手
    - [ ] T981.3.1 [終盤][テスト] 途中中断・Range 再試行・並列進捗集計の `pytest` 単体テストを追加 — 未着手
    - [ ] T981.3.2 [終盤][テスト] ロード状態機械遷移・鮮度判定・異常復帰の `pytest` 単体テストを追加 — 未着手
    - [ ] T981.3.3 [終盤][テスト] `worker-check`・`worker-memory-check` を Python 状態機械正本構成へ整合化 — 未着手
- [ ] T982 [終盤][Python][WebGPU] WebGPU パイプライン形態選定・バインド構成記述・起動グラフ組立（`gpu/{forms,tokenforms,start,block-cache,extensions}.ts` 計 1,117 行）の Python 計画正本化 — 未着手
  - [ ] T982.1 [終盤][Python] `gpu/forms.ts`・`tokenforms.ts`・`extensions.ts` のパイプライン選定 Python 化 — 未着手
    - [ ] T982.1.1 [終盤][Python] 層種別・量子化形式に応じた標準 WebGPU パイプライン形態・ワークグループ寸法選定を Python 計画器へ移行 — 未着手
    - [ ] T982.1.2 [終盤][Python] 拡張機能（MoE・MXFP4・Sparse・ViT）のパイプライン選定記述を Python 計画器へ移行 — 未着手
    - [ ] T982.1.3 [終盤][整理] TS 側 `forms.ts`・`tokenforms.ts`・`extensions.ts` を Python 記述表からの `createComputePipelineAsync` 発行のみへ縮退 — 未着手
  - [ ] T982.2 [終盤][Python] `gpu/start.ts`・`block-cache.ts` の起動計画とキャッシュ鍵管理の Python 化 — 未着手
    - [ ] T982.2.1 [終盤][Python] `gpu/start.ts` の初期化順序・依存グラフ組立を Python 正本へ集約 — 未着手
    - [ ] T982.2.2 [終盤][Python] `gpu/block-cache.ts` のブロックキャッシュ鍵設計・無効化ルールを Python 正本へ集約 — 未着手
    - [ ] T982.2.3 [終盤][整理] TS 側の重複起動判定ロジックを削除し薄い初期化ランナーへ縮退 — 未着手
  - [ ] T982.3 [終盤][テスト][CI] 全モデル家族パイプライン選定一致と Dawn 検証 — 未着手
    - [ ] T982.3.1 [終盤][テスト] 全 25 モデル家族×量子化形式でのパイプライン選定一致を `pytest` で検証 — 未着手
    - [ ] T982.3.2 [終盤][テスト] ブロックキャッシュ鍵の衝突ゼロ・パラメータ変更時失効を `pytest` で検証 — 未着手
    - [ ] T982.3.3 [終盤][CI] Dawn CI・`tests/gpu/` でパイプライン選定結果と推論出力の一致を確認 — 未着手
- [ ] T983 [終盤][Python][ランタイム] `src/runtime/forward/` 残余セットアップ・KV/ステージング計画・型定義（`forward/{alone,cache,gpusidehelpers,engine-types,staging,control}.ts` 計 877 行）の Python 正本化 — 未着手
  - [ ] T983.1 [終盤][Python] KV/ステージング配置計算と制御ビット定義の Python 化 — 未着手
    - [ ] T983.1.1 [終盤][Python] `cache.ts`・`staging.ts` の KV / ステージングバッファオフセット計算を `src/python/engine/plan.py` へ統合 — 未着手
    - [ ] T983.1.2 [終盤][Python] `control.ts` の制御ビットレイアウト・フラグ定義を Python 正本へ統合 — 未着手
    - [ ] T983.1.3 [終盤][Python] `engine-types.ts` を `scripts/gen_schema.py` による Python 正本からの自動生成へ移行 — 未着手
  - [ ] T983.2 [終盤][Python] `alone.ts`・`gpusidehelpers.ts` のロード時計画分離 — 未着手
    - [ ] T983.2.1 [終盤][Python] `alone.ts` の GPU 単独配置初期化パラメータ計算を Python 計画器へ移行 — 未着手
    - [ ] T983.2.2 [終盤][Python] `gpusidehelpers.ts` のハイブリッド補助配置計算を Python 計画器へ移行 — 未着手
    - [ ] T983.2.3 [終盤][整理] TS 側 `alone.ts`・`gpusidehelpers.ts` を実行ループ呼び出しのみへ簡素化 — 未着手
  - [ ] T983.3 [終盤][テスト] 生成型定義・オフセット整合・推論一致検証 — 未着手
    - [ ] T983.3.1 [終盤][テスト] `scripts/gen_schema.py --check` による `engine-types.ts` ドリフトゼロ検証を追加 — 未着手
    - [ ] T983.3.2 [終盤][テスト] KV・ステージングオフセットと制御ビット配置の整合を `pytest` で検証 — 未着手
    - [ ] T983.3.3 [終盤][テスト] `tests/gpu-part/`・`tests/runtime/` で初期化計画と推論結果の一致を確認 — 未着手
- [ ] T984 [終盤][Python][WASM] `kernels/` メタ定義生成（`blocks/types.ts` 378 行の Python 自動生成化）と `wasm64` 変換の `kernels/build.py` 集約検証 — 未着手
  - [ ] T984.1 [終盤][Python] `kernels/blocks/types.ts` の `schema/packings.json` Python 自動生成化 — 未着手
    - [ ] T984.1.1 [終盤][Python] `scripts/gen_schema.py` を拡張しスーパーブロック／IQ の定数・オフセット定義を `schema/packings.json` から自動生成 — 未着手
    - [ ] T984.1.2 [終盤][整理] 手書き `kernels/blocks/types.ts` を自動生成出力へ切替 — 未着手
    - [ ] T984.1.3 [終盤][CI] `gen_schema.py --check` に `kernels/blocks/types.ts` ドリフト防止検査を追加 — 未着手
  - [ ] T984.2 [終盤][Python] `kernels/wasm64.ts` 後段パッチの `kernels/build.py` 集約可否検証 — 未着手
    - [ ] T984.2.1 [終盤][評価] `afterCompile` の 64-bit メモリ宣言書換を `kernels/build.py` 内の純 Python WASM セクション書換へ寄せられるか検証 — 未着手
    - [ ] T984.2.2 [終盤][Python] 可能な 64-bit メモリ宣言書換を `kernels/build.py` へ統合 — 未着手
    - [ ] T984.2.3 [終盤][整理] `kernels/wasm64.ts` から移行済み処理を削除し AST パッチ最小部のみへ縮退 — 未着手
  - [ ] T984.3 [終盤][テスト] バイナリ一致と `wasm64` 回帰確認 — 未着手
    - [ ] T984.3.1 [終盤][テスト] 自動生成前後でコンパイル済み `.wasm` のバイナリ一致を確認 — 未着手
    - [ ] T984.3.2 [終盤][テスト] 全カーネル単体テスト（Q8_0・Q4_K・3 値・IQ・MXFP4）の通過を確認 — 未着手
    - [ ] T984.3.3 [終盤][テスト] `wasm64` 回帰テスト（`T947`）で変換前後バイナリと実行結果の一致を確認 — 未着手
- [ ] T985 [終盤][Python][UI] `src/page/` 末尾非 DOM 設定・モデル解決・入力整形ヘルパ（8 本計 600 行）の Python 正本化 — 未着手
  - [ ] T985.1 [終盤][Python] 設定既定値・モデル解決・プロンプト整形ルールの Python 集約 — 未着手
    - [ ] T985.1.1 [終盤][Python] `settings.ts`・`model.ts`・`target.ts`・`choosing.ts`・`folder.ts` の解決・検証ルールを `src/python/ui/config.py` へ移行 — 未着手
    - [ ] T985.1.2 [終盤][Python] `composer.ts`・`answer.ts` のプロンプト整形・応答整形ルールを Python 正本へ移行 — 未着手
    - [ ] T985.1.3 [終盤][Python] `shiki-langs.ts` の言語エイリアス定義を Python 正本へ移行 — 未着手
  - [ ] T985.2 [終盤][整理] 対象 8 ファイルの極薄 DOM 接着化 — 未着手
    - [ ] T985.2.1 [終盤][整理] `settings.ts`・`model.ts`・`target.ts`・`choosing.ts`・`folder.ts` を DOM/URL 値受け渡しのみへ縮小 — 未着手
    - [ ] T985.2.2 [終盤][整理] `composer.ts`・`answer.ts`・`shiki-langs.ts` から重複ビジネスルールを撤去 — 未着手
    - [ ] T985.2.3 [終盤][整理] 不要となった中間型・ヘルパエクスポートを整理 — 未着手
  - [ ] T985.3 [終盤][テスト] Python 境界テストと UI 回帰確認 — 未着手
    - [ ] T985.3.1 [終盤][テスト] `pytest` で設定既定値・モデル解決・プロンプト整形の境界テストを追加 — 未着手
    - [ ] T985.3.2 [終盤][テスト] 言語エイリアス解決とコードハイライト指定の単体テストを追加 — 未着手
    - [ ] T985.3.3 [終盤][テスト] ブラウザ E2E で設定復元・モデル切替・送信整形の回帰ゼロを確認 — 未着手
- [ ] T986 [終盤][Python][依存整理] Python 正本化に伴う不要 npm 依存撤去（`@huggingface/jinja`・`fflate`・`valibot`・旧 TS テスト依存）とバンドル軽量化 — 未着手
  - [ ] T986.1 [終盤][Python] ランタイム npm 依存（`@huggingface/jinja`・`fflate`・`valibot`）の撤去 — 未着手
    - [ ] T986.1.1 [終盤][整理] `T966`・`T968`・`T970` 完了後に `@huggingface/jinja` を `package.json` から削除し `template.py` へ完全切替 — 未着手
    - [ ] T986.1.2 [終盤][整理] `fflate` を `package.json` から削除し Python 標準 `zipfile` へ完全切替 — 未着手
    - [ ] T986.1.3 [終盤][整理] `valibot` を `package.json` から削除し Python スキーマ検証へ完全切替 — 未着手
  - [ ] T986.2 [終盤][整理] 開発用 npm 依存（`@babel/parser`・`amaro`・`selenium-webdriver`・`vitest` 等）の棚卸しと削減 — 未着手
    - [ ] T986.2.1 [終盤][整理] `T974`〜`T977` 完了後に不要となった `@babel/parser`・`amaro`・`selenium-webdriver`・`vitest` を `devDependencies` から削除 — 未着手
    - [ ] T986.2.2 [終盤][整理] `package-lock.json` を再生成し孤立パッケージ・`npm audit` 警告を解消 — 未着手
    - [ ] T986.2.3 [終盤][整理] 依存削除に伴う未使用設定・インポート残骸を全リポジトリから除去 — 未着手
  - [ ] T986.3 [終盤][計測][テスト] バンドル削減計測と全ビルド・CI 通過確認 — 未着手
    - [ ] T986.3.1 [終盤][計測] 撤去前後の `dist/` バンドルサイズ・`node_modules` 容量・初回ロード時間を計測記録 — 未着手
    - [ ] T986.3.2 [終盤][テスト] クリーン環境での `npm ci`・`npm run build`・`dist-check` 通過を確認 — 未着手
    - [ ] T986.3.3 [終盤][CI] 全 `pytest` と GitHub Actions ワークフローのグリーン通過を確認 — 未着手
- [ ] T987 [終盤][Python][CI] `.github/workflows/` 14 本（2,029 行）内のインライン Bash / Node スクリプトの Python CI ヘルパ（`scripts/ci/`）抽出・統一 — 未着手
  - [ ] T987.1 [終盤][Python] ワークフロー内インラインロジックの `scripts/ci/` 抽出 — 未着手
    - [ ] T987.1.1 [終盤][Python] プレビュー配信・ヘルスチェック待機・ログ採取を `scripts/ci/` Python モジュールへ抽出 — 未着手
    - [ ] T987.1.2 [終盤][Python] アーティファクト比較・`GITHUB_STEP_SUMMARY` サマリ整形を `scripts/ci/` へ抽出 — 未着手
    - [ ] T987.1.3 [終盤][Python] 環境準備・対象マトリクス選定・キャッシュ鍵判定ロジックを `scripts/ci/` へ統一 — 未着手
  - [ ] T987.2 [終盤][CI] 全 14 ワークフローの宣言的スリム化 — 未着手
    - [ ] T987.2.1 [終盤][CI] 大規模ワークフロー（`browsers.yml`・`gpu-prompt.yml`・`tests.yml`・`models.yml`）を `python3 scripts/ci/...` 呼び出しへ切替 — 未着手
    - [ ] T987.2.2 [終盤][CI] 残り 10 ワークフローのインライン Bash / Node 片を `scripts/ci/` 呼び出しへ統一 — 未着手
    - [ ] T987.2.3 [終盤][整理] ワークフロー YAML 間の重複ステップ定義を整理し行数を削減 — 未着手
  - [ ] T987.3 [終盤][テスト] CI ヘルパのローカル単体テストと全ワークフロー回帰検証 — 未着手
    - [ ] T987.3.1 [終盤][テスト] `scripts/ci/` の主要分岐（失敗判定・サマリ整形・対象選定）を `pytest` でローカル検証可能にする — 未着手
    - [ ] T987.3.2 [終盤][テスト] `workflows-check` で全 14 ワークフローの構文・呼び出し先実在を検証 — 未着手
    - [ ] T987.3.3 [終盤][CI] PR・手動起動で全ワークフローの実行回帰ゼロを確認 — 未着手
- [ ] T988 [終盤][Python][ランタイム] `forward/engine.ts`（573 行）・`gpuside.ts`（554 行）のロード時スクラッチ配置・重み表構築を Python 計画へ分離しホットループのみへ純化 — 未着手
  - [ ] T988.1 [終盤][Python] スクラッチ配置・層別オフセット表の Python 計画器抽出 — 未着手
    - [ ] T988.1.1 [終盤][Python] `createForward` 内のロード時スクラッチバッファオフセット計算を `src/python/engine/plan.py` へ移行 — 未着手
    - [ ] T988.1.2 [終盤][Python] 層別重みオフセット表構築ロジックを `src/python/engine/plan.py` へ移行 — 未着手
    - [ ] T988.1.3 [終盤][Python] `gpuside.ts` のロード時ハイブリッド配置テーブル計算を Python 計画器へ移行 — 未着手
  - [ ] T988.2 [終盤][整理] `engine.ts`・`gpuside.ts` のホットループ純化 — 未着手
    - [ ] T988.2.1 [終盤][整理] `engine.ts` を Python が渡すフラットなオフセット表を読むだけの純粋な 1 トークン実行ループへ縮退 — 未着手
    - [ ] T988.2.2 [終盤][整理] `gpuside.ts` からロード時計算分岐を撤去しハイブリッド実行ループのみへ縮退 — 未着手
    - [ ] T988.2.3 [終盤][テスト] 計画 JSON のスキーマ検証とオフセット重複・境界超過チェックを `pytest` に追加 — 未着手
  - [ ] T988.3 [終盤][ベンチマーク][テスト] 推論速度非劣化と数値一致の検証 — 未着手
    - [ ] T988.3.1 [終盤][テスト] 全モデル家族（Llama・Qwen3.5・Gemma 3/4・MoE・3 値・MXFP4）で分離前後のビット／許容誤差一致を確認 — 未着手
    - [ ] T988.3.2 [終盤][ベンチマーク] CPU・WebGPU の decode tok/s および prefill ms/tok に劣化がないことを計測確認 — 未着手
    - [ ] T988.3.3 [終盤][テスト] `tests/runtime/`・`tests/gpu/` 全契約テスト通過を確認 — 未着手
- [ ] T989 [終盤][Python][ランタイム] `gpu/block.ts` 初期化計画・`forward/threads.ts` スレッド分割計画の Python 分離と TS 設定ファイル整理 — 未着手
  - [ ] T989.1 [終盤][Python] `gpu/block.ts`・`forward/threads.ts` の計画ロジック Python 分離 — 未着手
    - [ ] T989.1.1 [終盤][Python] `gpu/block.ts` のブロック容量算出（`roomFor`）とバインド記述生成を Python 計画器へ移行 — 未着手
    - [ ] T989.1.2 [終盤][Python] `forward/threads.ts` のスレッド数・行チャンク分割計画・`shortWords` 文言を Python 計画器へ移行 — 未着手
    - [ ] T989.1.3 [終盤][整理] TS 側 `block.ts`・`threads.ts` をコマンド発行と `Atomics` 同期実行のみへ純化 — 未着手
  - [ ] T989.2 [終盤][整理] Python 化完了後の TS 設定ファイル最小化 — 未着手
    - [ ] T989.2.1 [終盤][整理] `T974`〜`T986` 完了後に不要となった `tsconfig.tests.json`・`vitest.config.ts`・`bunfig.toml` を撤去 — 未着手
    - [ ] T989.2.2 [終盤][整理] 残存 TS（ホットパス＋最小ブラウザ接着）用の最小 `tsconfig.json` へ集約 — 未着手
    - [ ] T989.2.3 [終盤][整理] `biome.json` の対象パスと除外ルールを最小 TS 構成へ整合化 — 未着手
  - [ ] T989.3 [終盤][テスト] 計画一致と最小構成ビルド・型検査確認 — 未着手
    - [ ] T989.3.1 [終盤][テスト] `roomFor`・スレッド分割計画の境界条件を `pytest` で検証 — 未着手
    - [ ] T989.3.2 [終盤][CI] `tests/runtime/`・Dawn CI でブロック実行・マルチスレッド同期の一致を確認 — 未着手
    - [ ] T989.3.3 [終盤][テスト] `npm run types`・`npm run lint`・`npm run build`・全 `pytest` の通過を確認 — 未着手
- [ ] T990 [終盤][Python][推論] サンプリング処理（`kernels/kernel/sample.ts` 337 行の重複除去）の `engine/sampler.py` 単一正本化 — 未着手
  - [ ] T990.1 [終盤][Python] `engine/sampler.py` への全バックエンド共通サンプリング統合 — 未着手
    - [ ] T990.1.1 [終盤][Python] CPU・WebGPU 共通でロジット（または Top-K 候補）を `engine/sampler.py` へ渡す統一インターフェースを実装 — 未着手
    - [ ] T990.1.2 [終盤][Python] `DRY`・`presence`・`frequency`・`logit_bias`・文法制約（`T916`）・Mirostat（`T959`）の全バックエンド一元実行を結線 — 未着手
    - [ ] T990.1.3 [終盤][Python] 温度 0（greedy）時の高速 `argmax` ショートカット契約を統一 — 未着手
  - [ ] T990.2 [終盤][整理] `kernels/kernel/sample.ts` 重複撤去とバイナリ軽量化 — 未着手
    - [ ] T990.2.1 [終盤][整理] `kernels/kernel/sample.ts` から重複サンプリング関数（`DRY`・`top-p`・`min-p`・ペナルティ群）を撤去 — 未着手
    - [ ] T990.2.2 [終盤][整理] WASM 側に高速 `argmax` と大語彙 Top-K 事前抽出のみを残しエクスポート表を更新 — 未着手
    - [ ] T990.2.3 [終盤][計測] 撤去前後の `.wasm` バイナリサイズ削減量を計測記録 — 未着手
  - [ ] T990.3 [終盤][ベンチマーク][テスト] オーバーヘッド計測と決定論的一致検証 — 未着手
    - [ ] T990.3.1 [終盤][ベンチマーク] 語彙 32k / 128k / 256k での Python サンプラ呼出オーバーヘッド（ms/tok）を計測し 1% 未満を確認 — 未着手
    - [ ] T990.3.2 [終盤][テスト] 固定シードでの CPU・WebGPU・Python 単体の出力トークン完全一致を `pytest` で検証 — 未着手
    - [ ] T990.3.3 [終盤][テスト] `tests/kernels/`・`tests/bench/sample-bench.ts` 関連回帰の全通過を確認 — 未着手
- [ ] T991 [終盤][Python][評価] `forward/{engineloop,attention,ffn,linear,convolution}.ts`（1,048 行）の Python 層駆動（`modelforward.py`）移行可否ベンチと段階統合 — 未着手
  - [ ] T991.1 [終盤][評価] Python 外側ループ駆動（`ctypes.CDLL` / WebGPU バッチ送信）のオーバーヘッド実測 — 未着手
    - [ ] T991.1.1 [終盤][ベンチマーク] 1 層ごとの Python→WASM（`ctypes.CDLL`）呼出コストと現行 TS `engineloop.ts` の tok/s 差を PC・iPhone・Android で計測 — 未着手
    - [ ] T991.1.2 [終盤][ベンチマーク] 1 層／バッチ単位の Python→WebGPU 駆動オーバーヘッドを実測比較 — 未着手
    - [ ] T991.1.3 [終盤][設計] 実測に基づき「Python 駆動へ統合する層制御」と「TS ホットループに据え置く層制御」の最終境界を確定 — 未着手
  - [ ] T991.2 [終盤][Python] 許容範囲内の層ディスパッチ統合と重複 TS 削減 — 未着手
    - [ ] T991.2.1 [終盤][Python] 速度劣化が許容範囲の非マルチスレッド／状態層／拡張層ディスパッチを `modelforward.py` 正本へ統合 — 未着手
    - [ ] T991.2.2 [終盤][整理] 統合済み重複層制御を `forward/{engineloop,attention,ffn,linear,convolution}.ts` から削減 — 未着手
    - [ ] T991.2.3 [終盤][ドキュメント] 最終境界と実測根拠を `docs/architecture.md` へ記録 — 未着手
  - [ ] T991.3 [終盤][テスト] 統合後の全家族数値一致と速度回帰確認 — 未着手
    - [ ] T991.3.1 [終盤][テスト] 統合後の全モデル家族で Python 駆動対 TS 駆動の出力ロジット一致を `pytest` で検証 — 未着手
    - [ ] T991.3.2 [終盤][ベンチマーク] `/benchmark/` 実測で許容閾値内の速度維持を確認 — 未着手
    - [ ] T991.3.3 [終盤][テスト] マルチスレッド・キャンセル・状態リセットの境界回帰テスト通過を確認 — 未着手
- [ ] T992 [終盤][Python][WebGPU] WebGPU 層別コマンド発行ロジック（`gpu/` 8 本計 1,609 行）の Python ディスパッチテープ生成＋極薄 TS リプレイ層化 — 未着手
  - [ ] T992.1 [終盤][Python] Python ディスパッチテープ生成器（`src/python/gpu/dispatch_plan.py`）の実装 — 未着手
    - [ ] T992.1.1 [終盤][Python] Decode（1 トークン）・Prefill（ブロック）の層別ディスパッチ命令列生成を `src/python/gpu/dispatch_plan.py` に実装 — 未着手
    - [ ] T992.1.2 [終盤][Python] Attention・MoE・Convolution・MXFP4 拡張層と uniform 更新オフセットのテープ生成を実装 — 未着手
    - [ ] T992.1.3 [終盤][Python] ディスパッチテープのバイナリ／フラット配列シリアライズ形式を定義 — 未着手
  - [ ] T992.2 [終盤][WebGPU][整理] 極薄 TS リプレイ層実装と既存 8 ファイルの縮退 — 未着手
    - [ ] T992.2.1 [終盤][WebGPU] 生成されたフラット命令列を `GPUComputePassEncoder` へ流し込む極薄 TS リプレイ層（約 80 行）を実装 — 未着手
    - [ ] T992.2.2 [終盤][整理] `gpu/{tokens,tokenrun,attention,tokenattention}.ts` の分岐・組立コードを撤去しリプレイ層へ統合 — 未着手
    - [ ] T992.2.3 [終盤][整理] `gpu/{linear,moe,convolution,mxfp4}.ts` の分岐・組立コードを撤去しリプレイ層へ統合 — 未着手
  - [ ] T992.3 [終盤][テスト][性能] テープ生成単体テスト・Dawn 一致・実機速度非劣化検証 — 未着手
    - [ ] T992.3.1 [終盤][テスト] 全モデル家族×量子化形式のディスパッチテープ整合を `pytest` で検証 — 未着手
    - [ ] T992.3.2 [終盤][CI] Dawn CI で全モデル家族の出力ロジット完全一致を検証 — 未着手
    - [ ] T992.3.3 [終盤][ベンチマーク] iPhone Safari・Android 実機で decode / prefill 速度非劣化を確認 — 未着手
- [ ] T993 [終盤][Python][Worker] `src/runtime/worker.ts`（288 行）のメッセージルータ・`loadOf`/`generate` 制御の Python RPC コントローラ集約 — 未着手
  - [ ] T993.1 [終盤][Python] Python Worker RPC コントローラ（`src/python/engine/worker_rpc.py`）の実装 — 未着手
    - [ ] T993.1.1 [終盤][Python] `init`・`load`・`generate`・`translate`・`cancel` の状態遷移を `src/python/engine/worker_rpc.py` へ集約 — 未着手
    - [ ] T993.1.2 [終盤][Python] 進捗イベント・エラー通知・キャンセル競合制御を Python RPC 層へ統一 — 未着手
    - [ ] T993.1.3 [終盤][Python] 同時リクエスト排他と構造化エラーレスポンス整形を実装 — 未着手
  - [ ] T993.2 [終盤][整理] `src/runtime/worker.ts` の極薄グルー化 — 未着手
    - [ ] T993.2.1 [終盤][整理] `worker.ts` の `loadOf`・`generate`・`translationSaid` 本体を撤去し Python RPC 呼び出しへ切替 — 未着手
    - [ ] T993.2.2 [終盤][整理] `src/runtime/worker.ts` を約 40 行の `onmessage` → Python 委譲と `postMessage` 転送のみへ縮退 — 未着手
    - [ ] T993.2.3 [終盤][整理] 転送バッファ（Transferable）所有権移動の境界契約を整理 — 未着手
  - [ ] T993.3 [終盤][テスト] Worker RPC 契約と中断・エラー復帰の検証 — 未着手
    - [ ] T993.3.1 [終盤][テスト] `pytest` で全メッセージ種別・途中中断・例外通知の単体テストを網羅 — 未着手
    - [ ] T993.3.2 [終盤][テスト] 連続モデル切替・同時リクエスト拒否の境界テストを追加 — 未着手
    - [ ] T993.3.3 [終盤][テスト] ブラウザ E2E でチャット生成・翻訳・モデル切替・キャンセルの回帰ゼロを確認 — 未着手
- [ ] T994 [終盤][Python][配信] `scripts/python_archive.py` の機能別アーカイブ遅延分割（`core` / `converter` / `gpu` / `benchmark` / `ui`）と Pyodide オンデマンド展開 — 未着手
  - [ ] T994.1 [終盤][Python] 機能別再現可能アーカイブ分割とサイズ予算管理 — 未着手
    - [ ] T994.1.1 [終盤][Python] `scripts/python_archive.py` を拡張し `core`・`converter`・`gpu`・`benchmark`・`ui` の決定論的 ZIP 分割生成を実装 — 未着手
    - [ ] T994.1.2 [終盤][Python] 各アーカイブのファイルサイズ上限予算チェックと差分レポートを追加 — 未着手
    - [ ] T994.1.3 [終盤][Python] アーカイブ別マニフェスト（ハッシュ・収録モジュール一覧）を生成 — 未着手
  - [ ] T994.2 [終盤][Worker] Pyodide オンデマンド遅延展開ローダ実装 — 未着手
    - [ ] T994.2.1 [終盤][Worker] `worker/pyodide.ts` に必要機能の初回利用時のみ対応 ZIP を取得・`unpackArchive` する遅延ローダを実装 — 未着手
    - [ ] T994.2.2 [終盤][Worker] 展開済みアーカイブ管理と重複 fetch 防止（in-flight Promise 共有）を実装 — 未着手
    - [ ] T994.2.3 [終盤][Worker] 遅延アーカイブ取得失敗時のリトライおよび安全エラー通知を実装 — 未着手
  - [ ] T994.3 [終盤][テスト][ベンチマーク] アーカイブ網羅・重複禁止・起動時間回帰検証 — 未着手
    - [ ] T994.3.1 [終盤][テスト] `src/python/` の全 `.py` がちょうど 1 つのアーカイブに収まり漏れ・重複がないことを検証する `pytest` 契約を追加 — 未着手
    - [ ] T994.3.2 [終盤][テスト] 遅延アーカイブ未取得→初回アクセス展開→2 回目キャッシュ再利用の E2E テストを追加 — 未着手
    - [ ] T994.3.3 [終盤][ベンチマーク] チャット初回起動時の Python 展開サイズと起動時間（ms）が分割前より短縮されることを実測確認 — 未着手
- [ ] T995 [終盤][Python][信頼性] Pyodide JS↔Python FFI 境界のゼロコピー転送・`PyProxy` リーク自動検知とライフサイクル統一 — 未着手
  - [ ] T995.1 [終盤][Python] ゼロコピー `memoryview` / `TypedArray` 橋渡しと `PyProxy` 自動解放ラッパ — 未着手
    - [ ] T995.1.1 [終盤][ランタイム] `toJs({ create_proxies: false })`・`create_pyproxies` 抑制・`try/finally` 自動 `destroy()` を強制する共通 FFI ヘルパを整備 — 未着手
    - [ ] T995.1.2 [終盤][Python] 大容量テンソル・ロジット・ディスパッチテープの受け渡しをコピー無し `memoryview` / `Uint32Array` ビューへ統一 — 未着手
    - [ ] T995.1.3 [終盤][ランタイム] 既存の生 `pyodide.globals.get()` / 直接 `PyProxy` 保持箇所を共通 FFI ヘルパ経由へ移行 — 未着手
  - [ ] T995.2 [終盤][テスト] `PyProxy` リーク・ゼロコピー検証スイート整備 — 未着手
    - [ ] T995.2.1 [終盤][テスト] ゼロコピー転送のバッファ非複製と例外発生時の確実な `destroy()` を単体テストで検証 — 未着手
    - [ ] T995.2.2 [終盤][テスト] 長時間生成・モデル切替・ベンチマーク反復後に未解放 `PyProxy` 数が 0 であることを検証する回帰テストを追加 — 未着手
    - [ ] T995.2.3 [終盤][テスト] `PyProxy` リークを意図的に発生させた際にテストが確実に失敗する負例検証を追加 — 未着手
  - [ ] T995.3 [終盤][実機][CI] 低 RAM ヒープ安定性確認と CI ゲート編入 — 未着手
    - [ ] T995.3.1 [終盤][実機] iPhone Safari 模擬メモリ負荷下で FFI 経由ヒープ増加が定数範囲内に収まることを確認 — 未着手
    - [ ] T995.3.2 [終盤][CI] FFI 境界の `PyProxy` リーク・メモリ増加回帰を `tests.yml` へ常時編入 — 未着手
    - [ ] T995.3.3 [終盤][ドキュメント] FFI ゼロコピー規約と `PyProxy` 禁止パターンを `AGENTS.md` / `docs/architecture.md` へ追記 — 未着手
- [ ] T996 [終盤][Python][起動] `src/python/` 遅延 import 最適化・循環依存禁止ゲート・`python_facts.py` 生成物最小化（Pyodide コールドスタート予算化） — 未着手
  - [ ] T996.1 [終盤][Python] 遅延 import 最適化と依存グラフ整理 — 未着手
    - [ ] T996.1.1 [終盤][Python] `src/python/` 全体の import グラフを解析し起動時不要モジュールを一覧化 — 未着手
    - [ ] T996.1.2 [終盤][Python] `core` 初期化時に変換・ベンチ・GPU 計画・マルチモーダル系が即時ロードされないよう遅延 import 化 — 未着手
    - [ ] T996.1.3 [終盤][Python] 不要なトップレベル `import numpy` を機能呼び出し時点へ遅延 — 未着手
  - [ ] T996.2 [終盤][整理] `scripts/python_facts.py`（`src/runtime/built/facts/`）の最小化 — 未着手
    - [ ] T996.2.1 [終盤][整理] `T968`〜`T970` 完了後に不要となった `src/runtime/built/facts/` 事前生成 TS モジュールを棚卸し — 未着手
    - [ ] T996.2.2 [終盤][整理] `scripts/python_facts.py` の出力を Pyodide 起動前ブートストラップに必要な最小集合のみへ縮退 — 未着手
    - [ ] T996.2.3 [終盤][整理] 削除した事前生成モジュール参照箇所を Python 側直接参照へ整理 — 未着手
  - [ ] T996.3 [終盤][テスト][CI] 循環 import 禁止・起動時間予算ゲート導入 — 未着手
    - [ ] T996.3.1 [終盤][テスト] 循環 import 禁止を静的検証する `pytest` ゲートを追加 — 未着手
    - [ ] T996.3.2 [終盤][テスト] 初回 `import llm` 所要時間上限（`python3 -X importtime` 計測）を検証する回帰テストを追加 — 未着手
    - [ ] T996.3.3 [終盤][CI] 最小化後の `make python`・`npm run build`・ブラウザ初回起動の回帰ゼロと CI 通過を確認 — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消・Python 優先方針の徹底）」→「高（実機安定化・WebGPU 性能）」→「中（推論基盤・軽量化・CI）」→「低（型安全・UX・整理）」の順で進める。

### T920 [低][カタログ][UX] 大型・3 値モデルのメモリ警告閾値統一（`T691` 残課題）と `maxBufferSize` 連動互換ガイド — 状態: **未着手**
- 背景: `T691` で保留だった 4 GB / 8 GB / 16 GB 警告文面の食い違いを整理し、iPhone Safari の `max buffer 683 MiB` 等と連動した端末適合表示を整備する。

#### T920.1 [低][カタログ] 4 GB / 8 GB / 16 GB 警告閾値と文面の統一（`T691` 残課題解消） — 状態: **未着手**
##### T920.1.1 [低][設計] Ternary Bonsai 4B（4 GB 端末）・Saluki 27B（8 GB 端末）・約 8,000 MB 対 16 GB 表記の統一閾値仕様を確定 — 状態: **未着手**
##### T920.1.2 [低][カタログ] `src/models/memory.ts` の警告判定ロジックを新閾値仕様へ更新 — 状態: **未着手**
##### T920.1.3 [低][カタログ] `catalog/models.json` のメモリ警告文面を全モデル一括統一 — 状態: **未着手**

#### T920.2 [低][UI] WebGPU `maxBufferSize`・モバイル上限に連動した `ModelPicker` 互換バッジ表示 — 状態: **未着手**
##### T920.2.1 [低][UI] 端末メモリおよび `adapter.limits.maxBufferSize` とモデル要件を照合する適合判定関数を実装 — 状態: **未着手**
##### T920.2.2 [低][UI] `ModelPicker.tsx` に超過モデルの事前注意バッジを表示 — 状態: **未着手**
##### T920.2.3 [低][UI] 超過モデル選択時に軽量代替モデルへの案内リンクを表示 — 状態: **未着手**

#### T920.3 [低][テスト] カタログ整合性と `ModelPicker` 互換バッジの契約テスト — 状態: **未着手**
##### T920.3.1 [低][テスト] `tests/contracts/models-check.ts` を新閾値に合わせて更新し全 237 モデルの整合を検証 — 状態: **未着手**
##### T920.3.2 [低][テスト] `tests/contracts/picker-ui-check.ts` へ低 `maxBufferSize`（683 MiB）時のバッジ表示テストを追加 — 状態: **未着手**
##### T920.3.3 [低][テスト] 高メモリ端末条件で不要な警告バッジが出ないことを回帰テストで確認 — 状態: **未着手**

### T921 [低][CI][ベンチマーク] `Run quick`（`?run=quick`・`T900`）の `bench-check.ts` ブラウザ E2E 編入 — 状態: **未着手**
- 背景: `T900` で追加した軽量・モバイル安全モードの回帰を防止するため CI で自動検証する。

#### T921.1 [低][テスト] `tests/bench/bench-check.ts` への `?run=quick` 実行検証追加 — 状態: **未着手**
##### T921.1.1 [低][テスト] `tests/bench/bench-check.ts` に `?run=quick` 実行フラグと 4 セクション（`device`・`cpu`・`gpu`・`nextgen`）完走アサーションを追加 — 状態: **未着手**
##### T921.1.2 [低][テスト] 5 段階 GPU 計画（`quick` モード）および重い 19 段階ステップ除外の検証を追加 — 状態: **未着手**
##### T921.1.3 [低][テスト] `?run=quick` 終了後の Markdown・JSON エクスポート構造と必須キー整合を検証 — 状態: **未着手**

#### T921.2 [低][CI] CI ワークフロー編入とモバイル軽量モード回帰監視 — 状態: **未着手**
##### T921.2.1 [低][CI] `.github/workflows/bench.yml` へ `?run=quick` E2E 検証ジョブを編入 — 状態: **未着手**
##### T921.2.2 [低][CI] `?run=quick` 完走時間・メモリ上限の閾値アラートを CI へ追加 — 状態: **未着手**
##### T921.2.3 [低][CI] 失敗時にスクリーンショット・コンソールログをアーティファクト保存する設定を追加 — 状態: **未着手**

#### T921.3 [低][ドキュメント] 運用手順の追記と実行確認 — 状態: **未着手**
##### T921.3.1 [低][ドキュメント] `docs/notes/dev-setup.md` にローカル `?run=quick` E2E 実行手順を追記 — 状態: **未着手**
##### T921.3.2 [低][ドキュメント] `docs/agents/verification.md` に `?run=quick` 回帰確認項目を追記 — 状態: **未着手**
##### T921.3.3 [低][テスト] CI（`bench.yml`）上で `?run=quick` ジョブの初回グリーン通過を確認 — 状態: **未着手**

### T922 [低][マルチモーダル][UX] マルチモーダル添付 UX 拡充（貼付・複数画像・パッチ予算表示・モバイル軽量リサイズ） — 状態: **未着手**
- 背景: `T887` で画像・動画フレーム入力は動作するが、クリップボード貼付・複数画像・パッチ消費トークン可視化・iPhone 高解像度写真の軽量リサイズを整備して実用性を高める。

#### T922.1 [低][UI] 画像添付導線と複数画像プレビュー UI の強化 — 状態: **未着手**
##### T922.1.1 [低][UI] `src/page/image.ts` へクリップボード貼付（Ctrl+V / Cmd+V）による画像取込を実装 — 状態: **未着手**
##### T922.1.2 [低][UI] チャット入力エリアへのドラッグ＆ドロップ画像取込を実装 — 状態: **未着手**
##### T922.1.3 [低][UI] 複数画像のサムネイル一覧・個別削除・並び替えプレビュー UI を実装 — 状態: **未着手**

#### T922.2 [低][実機][Python] パッチトークン予算表示とモバイル高解像度画像の自動軽量リサイズ — 状態: **未着手**
##### T922.2.1 [低][Python] Python 側 `mmproj.py` のパッチ計算と連動した想定消費トークン数・メモリ目安表示を実装 — 状態: **未着手**
##### T922.2.2 [低][実機] iPhone 写真ライブラリ由来の高解像度画像（EXIF 回転補正含む）をモデル上限解像度へ事前縮小 — 状態: **未着手**
##### T922.2.3 [低][実機] 非対応ファイル形式・サイズ超過時の安全エラーメッセージと添付クリアを実装 — 状態: **未着手**

#### T922.3 [低][テスト] マルチモーダル添付 UX の単体・E2E 検証 — 状態: **未着手**
##### T922.3.1 [低][テスト] パッチ消費トークン算出と EXIF 回転補正リサイズの単体テストを追加 — 状態: **未着手**
##### T922.3.2 [低][テスト] `tests/browser/` に複数画像貼付・並び替え・削除の E2E テストを追加 — 状態: **未着手**
##### T922.3.3 [低][テスト] サイズ超過・非対応形式添付時のエラー表示と復帰を E2E で検証 — 状態: **未着手**

### T923 [低][品質][評価] Python 正本による量子化フォーマット横断の自動品質回帰ベンチ（Q8_0 / Q4_K / MXFP4 / 3 値 / 1-bit） — 状態: **未着手**
- 背景: 量子化方式・カーネル・シェーダ変更時に品質劣化を見落とさないよう、日本語・英語・コード・翻訳の小規模評価セットを Python で一元実行できる回帰ベンチを整備する。

#### T923.1 [低][Python] 多言語・タスク横断ミニ評価セットと評価ランナー構築 — 状態: **未着手**
##### T923.1.1 [低][Python] `tests/eval/` に日本語・英語・コード・翻訳の固定ミニ評価データセットを整備 — 状態: **未着手**
##### T923.1.2 [低][Python] 量子化形式横断で Perplexity・厳密一致率・BLEU/chrF を算出する Python 評価ランナーを実装 — 状態: **未着手**
##### T923.1.3 [低][評価] Q8_0・Q4_K・MXFP4・3 値・1-bit 各形式のベースライン値を計測し JSON 記録 — 状態: **未着手**

#### T923.2 [低][Python] 品質劣化閾値判定と Markdown 比較レポート生成 — 状態: **未着手**
##### T923.2.1 [低][Python] ベースライン比の Perplexity 悪化・一致率低下の閾値判定ロジックを実装 — 状態: **未着手**
##### T923.2.2 [低][Python] フォーマット横断の Markdown 比較表・差分ハイライト自動生成を実装 — 状態: **未着手**
##### T923.2.3 [低][Python] 評価結果 JSON のスキーマ検証と履歴差分比較コマンドを追加 — 状態: **未着手**

#### T923.3 [低][CI][テスト] 回帰ベンチ単体テストと CI ワークフロー統合 — 状態: **未着手**
##### T923.3.1 [低][テスト] ダミーロジット入力での Perplexity / chrF 算出と劣化検知発火を `pytest` で検証 — 状態: **未着手**
##### T923.3.2 [低][CI] 量子化・カーネル変更 PR 時の自動品質回帰チェックジョブを追加 — 状態: **未着手**
##### T923.3.3 [低][CI] 手動起動ワークフローで全形式比較レポートを `GITHUB_STEP_SUMMARY` へ出力 — 状態: **未着手**

### T925 [低][開発者体験][Python] モデル診断・トークン確率（Top-k / Logprobs）＆レイヤー検査ビューアの Python 実装 — 状態: **未着手**
- 背景: カスタムモデル検証や量子化比較時に、出力トークンごとの上位候補確率・エントロピー・層別 NaN/統計をブラウザ上で即座に確認できるようにする。

#### T925.1 [低][Python] Python 側 Top-k 確率・エントロピー・層別診断トレース API — 状態: **未着手**
##### T925.1.1 [低][Python] `generation.py`・`sampler.py` に任意有効化できる Top-k 候補確率・Logprobs 抽出フックを実装 — 状態: **未着手**
##### T925.1.2 [低][Python] トークン別エントロピーと生成時間（ms）の診断メタデータ集計を実装 — 状態: **未着手**
##### T925.1.3 [低][Python] 層別活性値レンジ（min/max/norm）と NaN/Inf 発生層を要約する診断ダンプ機能を実装 — 状態: **未着手**

#### T925.2 [低][UI] トークン確率インスペクタと診断レポートコピー UI — 状態: **未着手**
##### T925.2.1 [低][UI] 回答トークンのホバー／タップで Top-5 候補・確率・生成 ms を表示するインスペクタ UI を実装 — 状態: **未着手**
##### T925.2.2 [低][UI] 層別診断サマリの表示パネルと異常層ハイライトを実装 — 状態: **未着手**
##### T925.2.3 [低][UI] 診断データの JSON / Markdown コピーボタンと診断モード切替トグルを追加 — 状態: **未着手**

#### T925.3 [低][テスト] 診断精度・ゼロオーバーヘッド検証 — 状態: **未着手**
##### T925.3.1 [低][テスト] `pytest` で Top-k 確率合計・エントロピー計算・NaN 検知精度を検証 — 状態: **未着手**
##### T925.3.2 [低][テスト] 診断モードオフ時のゼロオーバーヘッドとオン時の生成トークン完全一致を検証 — 状態: **未着手**
##### T925.3.3 [低][テスト] インスペクタポップオーバー表示とコピー出力形式の UI 契約テストを追加 — 状態: **未着手**

### T926 [低][実機][Python] マルチ端末ベンチマーク JSON 集約（Python）と `docs/performance.md` 実測比較表の自動生成 — 状態: **未着手**
- 背景: `/benchmark/` の JSON エクスポート（`T895`）を Python で集約し、iPhone Safari・macOS・Chromebook・Linux・Windows の実測比較表を再現可能に維持する。

#### T926.1 [低][Python] `/benchmark/` JSON 集約・比較表生成スクリプトの実装 — 状態: **未着手**
##### T926.1.1 [低][Python] `docs/notes/benchmarks/*.json` の共通スキーマ検証と正規化ローダを実装 — 状態: **未着手**
##### T926.1.2 [低][Python] `scripts/summarize_benchmarks.py` で端末横断 Markdown 比較表の生成ロジックを実装 — 状態: **未着手**
##### T926.1.3 [低][Python] `scripts/summarize_benchmarks.py` に `--check` 差分検知モードを追加 — 状態: **未着手**

#### T926.2 [低][ドキュメント] 実測アーカイブ拡充と `docs/performance.md` 同期 — 状態: **未着手**
##### T926.2.1 [低][記録] iPhone Safari（2026-12-10）をはじめ手元実機の JSON アーカイブを `docs/notes/benchmarks/` へ統一形式で保存 — 状態: **未着手**
##### T926.2.2 [低][ドキュメント] `docs/performance.md` に自動生成マーカー区間を配置し実測比較表を同期 — 状態: **未着手**
##### T926.2.3 [低][ドキュメント] 新規端末 JSON 追加手順を `docs/notes/benchmarks/README.md` に記載 — 状態: **未着手**

#### T926.3 [低][テスト][CI] 集計単体テストとドリフト防止 CI 組み込み — 状態: **未着手**
##### T926.3.1 [低][テスト] `pytest` で複数端末 JSON（`Run quick`・`Run all` 混在）の集計と欠損フィールド処理を検証 — 状態: **未着手**
##### T926.3.2 [低][テスト] `--check` が意図的な表ドリフトを非ゼロ終了で検出することを `pytest` で検証 — 状態: **未着手**
##### T926.3.3 [低][CI] `tests.yml` へ `summarize_benchmarks.py --check` を編入 — 状態: **未着手**

### T927 [低][UI][i18n] 3 ページ（チャット・`/benchmark/`・`/decide/`）の日英自動切替（i18n）とキーボード操作・a11y 完全対応 — 状態: **未着手**
- 背景: 画面文言に英語と日本語が混在しているため、ブラウザ言語に応じた日英切替とキーボード操作性を 3 ページ全体で統一する。

#### T927.1 [低][UI] 日英メッセージカタログ整備と自動・手動言語切替 — 状態: **未着手**
##### T927.1.1 [低][UI] チャット・`/benchmark/`・`/decide/` の全固定文言を抽出し日英メッセージ辞書（`ja`/`en`）を整備 — 状態: **未着手**
##### T927.1.2 [低][UI] `navigator.language` 初期判定・手動言語切替トグル・`localStorage` 永続化を 3 ページへ実装 — 状態: **未着手**
##### T927.1.3 [低][UI] 動的ステータス文言（進捗・エラー・単位表記）のプレースホルダ補間対応を実装 — 状態: **未着手**

#### T927.2 [低][UI] キーボードショートカットと 3 ページ a11y 補完 — 状態: **未着手**
##### T927.2.1 [低][UI] 送信・生成停止（Esc）・モデル検索（`/`）・新規会話のキーボードショートカットを実装 — 状態: **未着手**
##### T927.2.2 [低][UI] ショートカット一覧モーダルと `?` キー起動を実装 — 状態: **未着手**
##### T927.2.3 [低][UI] 3 ページの ARIA 属性・フォーカスリング・モーダルフォーカストラップを補完 — 状態: **未着手**

#### T927.3 [低][テスト] i18n 辞書整合テストと 3 ページ a11y 契約検証 — 状態: **未着手**
##### T927.3.1 [低][テスト] 日英キー欠落・余剰キー・プレースホルダ不一致を検出する静的テストを追加 — 状態: **未着手**
##### T927.3.2 [低][テスト] `tests/contracts/ui-a11y-check.ts` を `/benchmark/`・`/decide/` を含む 3 ページ全体へ拡張 — 状態: **未着手**
##### T927.3.3 [低][テスト] 言語切替後のリロード保持とキーボード操作完走をブラウザテストで検証 — 状態: **未着手**

### T930 [低][API][エコシステム] OpenAI 互換ストリーミング API ファサード（`chat.completions` 互換 JS/Python クライアント） — 状態: **未着手**
- 背景: 独自 Worker メッセージ形式を知らなくても既存アプリやスクリプトから `messages`・`stream: true` 形式で差し替え利用できるようにする。

#### T930.1 [低][Python] Python 側 OpenAI 互換リクエスト／チャンク整形 — 状態: **未着手**
##### T930.1.1 [低][Python] `src/python/engine/openai_compat.py` で `chat.completions` 互換リクエスト正規化と引数検証を実装 — 状態: **未着手**
##### T930.1.2 [低][Python] 非ストリーミング応答の `choices`・`usage` 集計フォーマットを実装 — 状態: **未着手**
##### T930.1.3 [低][Python] `stream: true` 用の `chat.completion.chunk` デルタ生成と `finish_reason` 付与を実装 — 状態: **未着手**

#### T930.2 [低][API] 薄いブラウザクライアントラッパ公開 — 状態: **未着手**
##### T930.2.1 [低][API] Worker を包む `createLocalClient()` と `chat.completions.create()` 非ストリーミング呼び出しを実装 — 状態: **未着手**
##### T930.2.2 [低][API] `AsyncIterable` ストリーミング返却と `AbortSignal` による途中中断を実装 — 状態: **未着手**
##### T930.2.3 [低][API] TypeScript 型定義エクスポートとエラーコードの OpenAI 形式正規化を整備 — 状態: **未着手**

#### T930.3 [低][テスト][ドキュメント] OpenAI 互換検証と利用サンプル整備 — 状態: **未着手**
##### T930.3.1 [低][テスト] `pytest` で非ストリーミング／ストリーミング双方の OpenAI スキーマ互換を検証 — 状態: **未着手**
##### T930.3.2 [低][テスト] ブラウザクライアントのストリーミング・`AbortSignal` 中断・エラー契約テストを追加 — 状態: **未着手**
##### T930.3.3 [低][ドキュメント] 外部アプリからの差し替え利用サンプルと API リファレンスを整備 — 状態: **未着手**

### T931 [中][信頼性][実機] OPFS 途中中断キャッシュの自動修復・GC とモバイルサーマルスロットル適応制御 — 状態: **未着手**
- 背景: iPhone Safari でダウンロードや変換の途中にタブが落とされると不完全な OPFS チャンクが残りストレージを圧迫する。また長時間生成時の熱垂れにも適応する必要がある。

#### T931.1 [中][OPFS] 不完全・孤立 OPFS キャッシュの自動検知とガベージコレクション — 状態: **未着手**
##### T931.1.1 [中][Python] チェックポイントマニフェスト（チャンク数・合計バイト・版）の整合検証ロジックを Python で実装 — 状態: **未着手**
##### T931.1.2 [中][Worker] 起動時の孤立・途中中断 OPFS チャンク自動検出と安全ガベージコレクションを実装 — 状態: **未着手**
##### T931.1.3 [中][UI] OPFS 管理 UI へ破損キャッシュ修復・ワンクリック再取得導線を追加 — 状態: **未着手**

#### T931.2 [低][実機] モバイル連続生成時のサーマルスロットル検知と適応制御 — 状態: **未着手**
##### T931.2.1 [低][Python] 生成中の直近 tok/s 移動平均から熱垂れ低下を検知するロジックを Python 側へ実装 — 状態: **未着手**
##### T931.2.2 [低][実機] 熱垂れ検知時のスレッド数／バッチ負荷緩和と回復時の段階復帰ロジックを実装 — 状態: **未着手**
##### T931.2.3 [低][UI] 熱垂れ緩和動作中の控えめな状態バッジ表示を実装 — 状態: **未着手**

#### T931.3 [中][テスト] OPFS GC・サーマル適応制御の単体・契約テスト — 状態: **未着手**
##### T931.3.1 [中][テスト] 途中欠損チャンク・孤立ファイル混在状態での OPFS GC 動作を契約テストで検証 — 状態: **未着手**
##### T931.3.2 [低][テスト] 擬似遅延データによる熱垂れ検知・負荷緩和・回復判定を `pytest` で検証 — 状態: **未着手**
##### T931.3.3 [中][テスト] 破損キャッシュ修復→再取得 UI 導線の回帰テストを追加 — 状態: **未着手**

### T932 [低][OPFS][UX] 変換済み OPFS モデルのファイル書き出し／再取り込みとカスタム設定プリセット共有 — 状態: **未着手**
- 背景: ブラウザ内で時間のかかる変換を終えたモデルを別端末（PC→iPhone 等）へ再変換なしで持ち運べるようにし、カスタム設定も共有可能にする。

#### T932.1 [低][OPFS] 変換済みチェックポイントの書き出し・再取り込み — 状態: **未着手**
##### T932.1.1 [低][OPFS] OPFS 保存済みチェックポイント＋マニフェストのストリーミングファイル書き出しを実装 — 状態: **未着手**
##### T932.1.2 [低][OPFS] 書き出しファイルのハッシュ・版整合検証付き OPFS 再取り込みを実装 — 状態: **未着手**
##### T932.1.3 [低][UI] ストレージ管理画面へ書き出し・取り込み進捗バーとキャンセル操作を追加 — 状態: **未着手**

#### T932.2 [低][UX] カスタムプリセット（モデル・システムプロンプト・生成設定）の URL / JSON 共有 — 状態: **未着手**
##### T932.2.1 [低][Python] プリセット定義（モデル・システムプロンプト・生成パラメータ）のシリアライズ・バリデーションを Python で実装 — 状態: **未着手**
##### T932.2.2 [低][UI] プリセット保存・一覧切替・URL コピー導線を UI へ追加 — 状態: **未着手**
##### T932.2.3 [低][UI] URL クエリ起動時のプリセット自動復元と JSON インポート導線を実装 — 状態: **未着手**

#### T932.3 [低][テスト] チェックポイント持ち運び・プリセット共有の回帰検証 — 状態: **未着手**
##### T932.3.1 [低][テスト] 書き出し→削除→再取り込み→推論一致の E2E 検証を追加 — 状態: **未着手**
##### T932.3.2 [低][テスト] 改ざん・破損アーカイブ取り込み時の安全拒否を単体テストで検証 — 状態: **未着手**
##### T932.3.3 [低][テスト] プリセット URL 復元と不正パラメータ拒否の `pytest`・E2E テストを追加 — 状態: **未着手**

### T933 [低][UI][Python] 2 モデル／量子化方式の同一プロンプト比較モード（出力・tok/s・TTFT 並列比較） — 状態: **未着手**
- 背景: 224 モデル・17 量子化形式の中から用途に合うモデルを選びやすくするため、省メモリな逐次実行による 2 モデル比較モードを用意する。

#### T933.1 [低][Python] 比較セッション管理と差分・速度サマリ整形 — 状態: **未着手**
##### T933.1.1 [低][Python] `src/python/engine/compare.py` で 2 モデル実行セッション状態管理を実装 — 状態: **未着手**
##### T933.1.2 [低][Python] TTFT・tok/s・使用メモリのメトリクス集計と差分算出を実装 — 状態: **未着手**
##### T933.1.3 [低][Python] 出力比較サマリと Markdown 比較表エクスポータを実装 — 状態: **未着手**

#### T933.2 [低][UI] 省メモリ逐次実行 2 ペイン比較 UI — 状態: **未着手**
##### T933.2.1 [低][UI] モデル A 実行→メモリ完全解放→モデル B 実行の省メモリ逐次オーケストレーションを実装 — 状態: **未着手**
##### T933.2.2 [低][UI] 2 ペイン並列出力表示と速度比較バッジ（TTFT・tok/s 比率）を実装 — 状態: **未着手**
##### T933.2.3 [低][UI] 比較結果の Markdown コピーボタンと途中中断キャンセル制御を追加 — 状態: **未着手**

#### T933.3 [低][テスト] 比較モードの単体・ブラウザ検証 — 状態: **未着手**
##### T933.3.1 [低][テスト] `pytest` で比較レポート生成・片側失敗／欠損ケースの整形を検証 — 状態: **未着手**
##### T933.3.2 [低][テスト] モデル A 終了後にメモリが解放されてモデル B が起動することを契約テストで検証 — 状態: **未着手**
##### T933.3.3 [低][テスト] 2 ペイン表示と途中中断キャンセルをブラウザテストで検証 — 状態: **未着手**

### T934 [低][UX][音声] ブラウザ標準 Web Speech API（音声入力・文単位ストリーミング読み上げ）によるゼロ容量ハンズフリー対話 — 状態: **未着手**
- 背景: 重量級ニューラル TTS（`T881` 見送り）と異なり追加モデル容量 0 MB のブラウザ標準 API を使い、モバイルでのハンズフリー対話を提供する。

#### T934.1 [低][Python] 日本語・英語の文境界ストリーミング分割（`sentence_stream.py`） — 状態: **未着手**
##### T934.1.1 [低][Python] `src/python/engine/sentence_stream.py` で日英句点・感嘆符・改行による文境界バッファを実装 — 状態: **未着手**
##### T934.1.2 [低][Python] コードブロック・URL・Markdown 記号の読み上げ除外フィルタを実装 — 状態: **未着手**
##### T934.1.3 [低][Python] 省略記号・小数点・括弧内文末の誤分割防止ルールを実装 — 状態: **未着手**

#### T934.2 [低][UI] マイク入力・自動読み上げトグルと非対応ブラウザ安全フォールバック — 状態: **未着手**
##### T934.2.1 [低][UI] `SpeechRecognition` 音声入力ボタンと発話確定送信フローを実装 — 状態: **未着手**
##### T934.2.2 [低][UI] `speechSynthesis` 文単位読み上げキューと割り込み停止制御（既定オフ）を実装 — 状態: **未着手**
##### T934.2.3 [低][UI] Web Speech API 非対応環境での自動非表示・権限拒否時の安全通知を実装 — 状態: **未着手**

#### T934.3 [低][テスト] 文分割・音声 UI 契約テスト — 状態: **未着手**
##### T934.3.1 [低][テスト] `pytest` で日英混在・Markdown 記号・小数点・省略記号の文分割境界を検証 — 状態: **未着手**
##### T934.3.2 [低][テスト] モック `SpeechRecognition` / `speechSynthesis` による開始・中断・キュー消化の契約テストを追加 — 状態: **未着手**
##### T934.3.3 [低][テスト] API 未実装環境で例外なく非表示フォールバックすることを契約テストで検証 — 状態: **未着手**

### T936 [低][推論][Python] コンテキスト長超過時の自動スライドウィンドウ／Attention Sink 圧縮の Python 実装 — 状態: **未着手**
- 背景: 長時間チャットで `seq_len` 上限へ到達した際にシステムプロンプトを失わず安全に会話を継続できるよう Python 正本でコンテキスト管理を実装する。

#### T936.1 [低][Python] Attention Sink（先頭保持）＋KV スライド／中間要約圧縮（`context_window.py`） — 状態: **未着手**
##### T936.1.1 [低][Python] `src/python/engine/context_window.py` で Attention Sink（先頭システムトークン保持）境界計算を実装 — 状態: **未着手**
##### T936.1.2 [低][Python] ローリング KV スライドと RoPE 相対位置再計算を実装 — 状態: **未着手**
##### T936.1.3 [低][Python] 非スライド対応モデル向けの中間ターン要約圧縮フォールバックを実装 — 状態: **未着手**

#### T936.2 [低][UI] コンテキスト残量バーと自動圧縮通知表示 — 状態: **未着手**
##### T936.2.1 [低][UI] チャット入力欄付近に現在トークン数／上限ゲージを表示 — 状態: **未着手**
##### T936.2.2 [低][UI] 残量 85% 超過時の注意色切替と自動圧縮予告ツールチップを追加 — 状態: **未着手**
##### T936.2.3 [低][UI] 自動圧縮発生時の控えめなトースト通知と圧縮トークン件数表示を実装 — 状態: **未着手**

#### T936.3 [低][テスト] コンテキスト圧縮整合性と UI 通知テスト — 状態: **未着手**
##### T936.3.1 [低][テスト] `pytest` で `seq_len` 超過時の位置整合・RoPE 位相・Attention Sink 保持を検証 — 状態: **未着手**
##### T936.3.2 [低][テスト] `pytest` で中間ターン要約フォールバック発動条件とシステムプロンプト不変性を検証 — 状態: **未着手**
##### T936.3.3 [低][テスト] ゲージ更新と圧縮イベント通知表示の契約テストを追加 — 状態: **未着手**

### T937 [低][推論][Python] ローカル LoRA アダプタ（`.safetensors`）の変換時マージ（Python 正本） — 状態: **未着手**
- 背景: 10〜50 MB 程度の軽量 LoRA アダプタをベースモデルへ Python 変換時にマージ（$W' = W + (lpha / r) B A$）できるようにし、特化型日本語・コードモデルの導入コストを下げる。

#### T937.1 [低][Python] LoRA メタ解析と変換時マージ（`src/python/convert/lora.py`） — 状態: **未着手**
##### T937.1.1 [低][Python] `src/python/convert/lora.py` で `adapter_config.json`（`r`・`lora_alpha`・`target_modules`）解析を実装 — 状態: **未着手**
##### T937.1.2 [低][Python] `lora_A`/`lora_B` テンソル読込とスケーリング加算マージ（$W' = W + (lpha / r) B A$）を実装 — 状態: **未着手**
##### T937.1.3 [低][Python] マージ済み重みの再量子化（Q8_0 / Q4_K / 3 値）パイプライン結線を実装 — 状態: **未着手**

#### T937.2 [低][UI][OPFS] `?lora=` / ローカル LoRA 指定導線とキャッシュ鍵分離 — 状態: **未着手**
##### T937.2.1 [低][UI] URL パラメータ（`?lora=`）の解析と検証ロジックを実装 — 状態: **未着手**
##### T937.2.2 [低][UI] カスタムモデル設定欄にローカル LoRA `.safetensors` ファイル選択 UI を追加 — 状態: **未着手**
##### T937.2.3 [低][OPFS] ベースモデルと衝突しない LoRA ハッシュ付き OPFS キャッシュ鍵分離を実装 — 状態: **未着手**

#### T937.3 [低][テスト] LoRA マージ数値一致とキャッシュ分離の検証 — 状態: **未着手**
##### T937.3.1 [低][テスト] `pytest` で小規模ダミーモデルに対する LoRA マージ後の FP32 リファレンス数値一致を検証 — 状態: **未着手**
##### T937.3.2 [低][テスト] 不正 `r`・次元不一致・非対応 `target_modules` の明示エラーを `pytest` で検証 — 状態: **未着手**
##### T937.3.3 [低][テスト] LoRA 指定時の OPFS キャッシュ鍵分離とマージ済み再起動を E2E で検証 — 状態: **未着手**

### T938 [低][品質][Python] Python コードベース厳格化（`pyright` strict 化・`ruff` 拡充・500 行超モジュール分割） — 状態: **未着手**
- 背景: `T966`〜`T971` で Python をプロジェクトの単一正本とするのに合わせ、`src/python/` 自体の型安全性とモジュール粒度を引き上げる。

#### T938.1 [低][Python] `pyright`・`ruff` ルール強化と型注釈補完 — 状態: **未着手**
##### T938.1.1 [低][Python] `pyproject.toml` の `pyright` 厳格度と `ruff` 検査ルール段階引き上げ設定を整備 — 状態: **未着手**
##### T938.1.2 [低][Python] `src/python/convert/` の未注釈関数・暗黙 `Any`・`per-file-ignores` を解消 — 状態: **未着手**
##### T938.1.3 [低][Python] `src/python/engine/` の未注釈関数・暗黙 `Any`・`per-file-ignores` を解消 — 状態: **未着手**

#### T938.2 [低][整理] 500 行超の `src/python/` 肥大モジュール分割 — 状態: **未着手**
##### T938.2.1 [低][整理] `mmproj.py`（576 行）を前処理・モデル変換・検証サブモジュールへ分割 — 状態: **未着手**
##### T938.2.2 [低][整理] `document.py`（560 行）をパーサ・チャンク分割・再構築サブモジュールへ分割 — 状態: **未着手**
##### T938.2.3 [低][整理] `conduct.py`（524 行）・`layouts.py`（506 行）を責務別サブモジュールへ分割 — 状態: **未着手**

#### T938.3 [低][CI][テスト] 厳格化・分割後の全テスト・アーカイブ整合検証 — 状態: **未着手**
##### T938.3.1 [低][CI] `npm run lint`（`ruff`＋`pyright`）のゼロエラー通過と CI ゲート適用を確認 — 状態: **未着手**
##### T938.3.2 [低][テスト] `scripts/python_archive.py` の再生成と全 `pytest` 通過を確認 — 状態: **未着手**
##### T938.3.3 [低][テスト] ブラウザ E2E で分割後のインポート・推論回帰がないことを確認 — 状態: **未着手**

### T939 [低][ドキュメント][運用] `CHANGELOG.md` 自動生成（Python）とコントリビュータ向けドキュメント最新化 — 状態: **未着手**
- 背景: 875 件超の完了アーカイブ（`docs/tasks/T*.md`）から主要マイルストーンを自動要約し、Python 正本構成に合わせた開発ガイドを最新維持する。

#### T939.1 [低][Python] `docs/tasks/T*.md` からの `CHANGELOG.md` 自動生成 — 状態: **未着手**
##### T939.1.1 [低][Python] `docs/tasks/T*.md` から日付・タグ・要約を抽出するパーサを `scripts/gen_changelog.py` に実装 — 状態: **未着手**
##### T939.1.2 [低][Python] 日付・領域別の決定論的 `CHANGELOG.md` フォーマッタを実装 — 状態: **未着手**
##### T939.1.3 [低][Python] `scripts/gen_changelog.py --check` による鮮度・差分検査モードを実装 — 状態: **未着手**

#### T939.2 [低][ドキュメント] `docs/notes/adding/` の Python 正本対応と開発ガイド最新化 — 状態: **未着手**
##### T939.2.1 [低][ドキュメント] `docs/notes/adding/` のモデル家族追加ガイドを最新 Python 正本構成へ更新 — 状態: **未着手**
##### T939.2.2 [低][ドキュメント] 量子化方式・カーネル追加ガイドを最新構成へ更新 — 状態: **未着手**
##### T939.2.3 [低][ドキュメント] コントリビュータ向け手順・参照パス一覧の古記述を一掃 — 状態: **未着手**

#### T939.3 [低][テスト][CI] 決定論性・リンク切れ検査と CI 編入 — 状態: **未着手**
##### T939.3.1 [低][テスト] `pytest` で `gen_changelog.py` の決定論的出力と `--check` 失敗検知を検証 — 状態: **未着手**
##### T939.3.2 [低][テスト] `docs/` 全体の内部相対リンク切れ・孤立ページを検出する `pytest` 検査を追加 — 状態: **未着手**
##### T939.3.3 [低][CI] リンク切れ・`CHANGELOG.md` 鮮度チェックを `tests.yml` へ編入 — 状態: **未着手**

### T940 [低][コンテナ][Python] `Dockerfile` マルチステージ軽量化・`.dockerignore` 追加・COI 対応 Python 静的サーバ化 — 状態: **未着手**
- 背景: 現行 `Dockerfile` は `.dockerignore` がなく `.git/` や `node_modules/` を含む単一 `node:26` イメージ上で `npm run preview` を起動している。セルフホスト配信を軽量・安全にする。

#### T940.1 [低][コンテナ] `.dockerignore` 追加と `Dockerfile` マルチステージビルド化 — 状態: **未着手**
##### T940.1.1 [低][コンテナ] `.dockerignore` を追加し `.git/`・`node_modules/`・`.tmp/`・`.venv/`・ローカルチェックポイントの混入を排除 — 状態: **未着手**
##### T940.1.2 [低][コンテナ] `Dockerfile` をビルド段（Node＋Python）と軽量実行段（Python slim＋`dist/` のみ）のマルチステージへ分割 — 状態: **未着手**
##### T940.1.3 [低][コンテナ] 非 root ユーザ実行と `HEALTHCHECK` 命令を `Dockerfile` へ追加 — 状態: **未着手**

#### T940.2 [低][Python] COI ヘッダ付与 Python 静的サーバ（`scripts/serve_dist.py`） — 状態: **未着手**
##### T940.2.1 [低][Python] `COOP: same-origin`・`COEP: require-corp` と厳密 MIME 型（`.wasm`/`.js`/`.mjs`）を返す `scripts/serve_dist.py` を実装 — 状態: **未着手**
##### T940.2.2 [低][セキュリティ] パストラバーサル拒否・ディレクトリ一覧無効化を実装 — 状態: **未着手**
##### T940.2.3 [低][Python] 環境変数／CLI 引数でのポート・バインドアドレス・配信ルート指定を実装 — 状態: **未着手**

#### T940.3 [低][テスト] 静的サーバ・コンテナイメージの回帰検証 — 状態: **未着手**
##### T940.3.1 [低][テスト] `pytest` で `serve_dist.py` の COI ヘッダ付与・MIME 型・404 応答を検証 — 状態: **未着手**
##### T940.3.2 [低][テスト] `pytest` で `../` パストラバーサルとディレクトリ列挙の拒否を検証 — 状態: **未着手**
##### T940.3.3 [低][テスト] マルチステージビルド後のイメージサイズ削減量と非 root 起動・ヘルスチェックを検証 — 状態: **未着手**

### T941 [低][WebGPU][推論] `docs/webgpu.md` 除外条件の段階解消（Gemma 2 `SOFTCAP` Attention と Safari 小モデル GPU 配置） — 状態: **未着手**
- 背景: `docs/webgpu.md` の除外条件のうち、Gemma 2 `SOFTCAP` Attention は CPU 固定のままであり、また Safari は `navigator.deviceMemory` 不明のため `maxBufferSize`（683 MiB）に余裕で収まる小モデルでも埋め込み／分類器が GPU へ乗らない。

#### T941.1 [低][WebGPU] Gemma 2 `SOFTCAP` Attention の WebGPU シェーダ対応 — 状態: **未着手**
##### T941.1.1 [低][WebGPU] Attention シェーダへ `tanh(score / cap) * cap` の `SOFTCAP` 計算経路を追加 — 状態: **未着手**
##### T941.1.2 [低][WebGPU] uniform 構造体へ `softcap` パラメータを追加し `0` 時のゼロオーバーヘッド分岐を実装 — 状態: **未着手**
##### T941.1.3 [低][WebGPU] `docs/webgpu.md` 準拠の除外判定から Gemma 2 `SOFTCAP` を解除し GPU ルーティングを有効化 — 状態: **未着手**

#### T941.2 [低][WebGPU][実機] Safari（`deviceMemory` 不明）での `maxBufferSize` 基準による小モデル埋め込み／分類器 GPU 配置 — 状態: **未着手**
##### T941.2.1 [低][Python] `adapter.limits.maxBufferSize` に対する安全余裕率から小モデル埋め込み／分類器の GPU 配置可否を判定するロジックを実装 — 状態: **未着手**
##### T941.2.2 [低][ランタイム] `gpufit` 判定へ Safari 模擬条件（`deviceMemory=undefined`）時の小モデル許可経路を結線 — 状態: **未着手**
##### T941.2.3 [低][ドキュメント] `docs/webgpu.md` の除外条件一覧を最新挙動へ更新 — 状態: **未着手**

#### T941.3 [低][CI][テスト] `SOFTCAP` 数値一致と Safari `gpufit` 検証 — 状態: **未着手**
##### T941.3.1 [低][CI] Dawn CI（`gpu-prompt.yml`）で Gemma 2 `SOFTCAP` Attention の CPU 対比数値一致を検証 — 状態: **未着手**
##### T941.3.2 [低][テスト] `gpufit` 単体テストで Safari 模擬条件（`deviceMemory=undefined`, `maxBufferSize=683 MiB`）の許可／拒否境界を検証 — 状態: **未着手**
##### T941.3.3 [低][テスト] 既存モデル（`softcap=0`）の数値・性能回帰がないことを確認 — 状態: **未着手**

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

### T945 [低][マルチモーダル][Python] Gemma 4 Audio Tower 等に向けたブラウザ音声入力（PCM／メルスペクトログラム）パイプライン — 状態: **未着手**
- 背景: `T934`（Web Speech API によるテキスト音声入出力）とは別に、Gemma 4 の Audio Tower 等へ音声テンソルを直接渡すネイティブ音声マルチモーダル入力経路が未実装である。

#### T945.1 [低][Python] Python 音声前処理とモデル変換対応 — 状態: **未着手**
##### T945.1.1 [低][Python] 16 kHz モノラル PCM リサンプリングを NumPy（`src/python/engine/audio.py`）に実装 — 状態: **未着手**
##### T945.1.2 [低][Python] STFT・メルフィルタバンク・対数メルスペクトログラム変換を `src/python/engine/audio.py` に実装 — 状態: **未着手**
##### T945.1.3 [低][Python] `convert/families/gemma4.py` の Audio Tower 重み変換・メタデータ出力を実装 — 状態: **未着手**

#### T945.2 [低][UI] ブラウザ音声取り込み（ファイル・マイク）と推論接続 — 状態: **未着手**
##### T945.2.1 [低][UI] Web Audio API（`AudioContext.decodeAudioData`）で `.wav`/`.mp3`/`.webm` を Float32 PCM 化し Worker へ転送する薄いグルーを実装 — 状態: **未着手**
##### T945.2.2 [低][UI] マイク録音キャプチャと音声長さ上限ガードを実装 — 状態: **未着手**
##### T945.2.3 [低][UI] チャット入力欄への音声添付・波形プレビュー・削除 UI を実装 — 状態: **未着手**

#### T945.3 [低][テスト] 音声前処理精度・取り込み異常系の検証 — 状態: **未着手**
##### T945.3.1 [低][テスト] 合成正弦波・音声フィクスチャによるメル特徴量の参照一致を `pytest` で検証 — 状態: **未着手**
##### T945.3.2 [低][テスト] Gemma 4 Audio Tower 重み変換と推論前段接続の `pytest` 検証を追加 — 状態: **未着手**
##### T945.3.3 [低][テスト] 音声添付・長さ超過拒否・非対応フォーマット時のエラー表示を単体／統合テストで検証 — 状態: **未着手**

### T946 [中][品質][Python] Python 単体テスト未網羅モジュール（33 本）のカバレッジ補完とブランチカバレッジ閾値ゲート導入 — 状態: **未着手**
- 背景: `src/python/` のうち 33 モジュールに直接対応する単体テストファイルが無く、`pyproject.toml` にカバレッジ計測設定も未導入である。Python 正本化（`T966`〜`T971`）の安全網としてテスト網羅率を引き上げる。

#### T946.1 [中][Python] `coverage.py` 計測基盤と未網羅モジュールの棚卸し — 状態: **未着手**
##### T946.1.1 [中][Python] `pyproject.toml` に `[tool.coverage.run]` / `[tool.coverage.report]` 設定を追加 — 状態: **未着手**
##### T946.1.2 [中][Python] `src/python/` 全体の行・分岐カバレッジ現状レポートを自動算出し未網羅箇所を可視化 — 状態: **未着手**
##### T946.1.3 [中][Python] 直接テスト欠落 33 モジュール（`convert/` 12 本・`engine/` 21 本）の優先順位と目標カバレッジ表を策定 — 状態: **未着手**

#### T946.2 [中][テスト] `convert/`・`engine/` 欠落単体テストの段階追加 — 状態: **未着手**
##### T946.2.1 [中][テスト] `convert/` 未網羅モジュール（`config`/`family`/`gguf_tokenizer`/`grids`/`mlx`/`readers`/`stream`/`vocabulary` 等）の境界値・異常系 `pytest` を追加 — 状態: **未着手**
##### T946.2.2 [中][テスト] `engine/` コア未網羅モジュール（`decide`/`generation`/`layers`/`layouts`/`model`/`modelforward` 等）の決定論的検証 `pytest` を追加 — 状態: **未着手**
##### T946.2.3 [中][テスト] `engine/` 補助未網羅モジュール（`packing`/`sampler`/`video` 等）の `pytest` を追加 — 状態: **未着手**

#### T946.3 [中][CI] カバレッジ下限ラチェットゲート導入と可視化 — 状態: **未着手**
##### T946.3.1 [中][CI] `pytest --cov` の最小カバレッジ下限（ラチェット方式）チェックを `tests.yml` へ組み込み — 状態: **未着手**
##### T946.3.2 [中][CI] PR ごとの行・分岐カバレッジ要約を `GITHUB_STEP_SUMMARY` へ出力 — 状態: **未着手**
##### T946.3.3 [中][ドキュメント] ローカルでのカバレッジ計測・HTML レポート確認手順を `docs/agents/verification.md` へ追記 — 状態: **未着手**

### T947 [低][WASM][性能] `kernels/` ビルド最適化（`wasm-opt`・サイズ予算）と `wasm64`（4 GiB 超アドレス空間）自動回帰ハーネス拡充 — 状態: **未着手**
- 背景: `kernels/build.py` は `asc -O3` のみで後段 `wasm-opt` やバイナリサイズ予算チェックを持たず、`kernels/wasm64.ts` の AssemblyScript パッチもバージョン更新時の破損検知が薄い。

#### T947.1 [低][WASM] `kernels/build.py` のサイズ計測と `wasm-opt` 適用検証 — 状態: **未着手**
##### T947.1.1 [低][Python] 全出力 `.wasm` / `.so`（標準・relaxed・shared・wasm64）のサイズとセクション構成を出力・予算検査する機能を `kernels/build.py` へ追加 — 状態: **未着手**
##### T947.1.2 [低][WASM] `wasm-opt`（SIMD / relaxed SIMD / memory64 フラグ付き）の速度・サイズ効果ベンチを実施 — 状態: **未着手**
##### T947.1.3 [低][WASM] `dylink.0` 非破壊・data セクション不在を維持した `wasm-opt` 安全適用を `kernels/build.py` へ組み込み — 状態: **未着手**

#### T947.2 [低][WASM][テスト] `wasm64` 境界回帰と AssemblyScript パッチ契約テスト — 状態: **未着手**
##### T947.2.1 [低][テスト] `>4 GiB` 仮想オフセット（`BigInt` ポインタ演算）での `mul_mat_vec` アドレス計算回帰テストを追加 — 状態: **未着手**
##### T947.2.2 [低][テスト] `>4 GiB` 仮想オフセットでの `flash_attn`・`blocks` アドレス計算回帰テストを追加 — 状態: **未着手**
##### T947.2.3 [低][テスト] AssemblyScript 更新時に `kernels/wasm64.ts` の `afterParse` / `afterCompile` パッチ破損を即検知する契約テストを追加 — 状態: **未着手**

#### T947.3 [低][CI] ビルドサイズ予算・`wasm64` 回帰の CI 編入 — 状態: **未着手**
##### T947.3.1 [低][CI] バイナリサイズ予算チェックを `tests.yml` へ編入 — 状態: **未着手**
##### T947.3.2 [低][CI] `wasm64` 境界回帰・パッチ契約テストを `tests.yml` へ編入 — 状態: **未着手**
##### T947.3.3 [低][記録] `wasm-opt` 適用前後のサイズ・主要カーネル速度比を記録 — 状態: **未着手**

### T948 [中][UX][Python] ローカル `.gguf`／HF モデルフォルダのブラウザ直接読込（File System Access API）とカスタム HF ミラー対応 — 状態: **未着手**
- 背景: 外部ネットワークを介さず手元の `.gguf` ファイルやダウンロード済み Hugging Face モデルフォルダをブラウザへ直接読み込む経路（`showDirectoryPicker` / `webkitdirectory`）およびカスタム HF ミラー（`?hf_endpoint=`）指定が未実装である。

#### T948.1 [中][Python][UI] ローカル `.gguf` 単体／モデルフォルダ直接読込パイプライン — 状態: **未着手**
##### T948.1.1 [中][UI] ファイルドロップ・`showDirectoryPicker`・`<input webkitdirectory>` フォールバックのローカル選択 UI を実装 — 状態: **未着手**
##### T948.1.2 [中][Python] `src/python/convert/sources.py` へローカル File/Blob ストリームソースを追加 — 状態: **未着手**
##### T948.1.3 [中][Worker] ローカル `.gguf`・HF フォルダを OPFS へ直接変換・保存する経路と進捗表示を実装 — 状態: **未着手**

#### T948.2 [低][Python][設定] カスタム HF ミラー（`?hf_endpoint=` / 設定欄）と安全検証 — 状態: **未着手**
##### T948.2.1 [低][Python] 許可スキーム（`https://`・`http://localhost`）検証付きのミラー URL 解決ロジックを Python 正本で実装 — 状態: **未着手**
##### T948.2.2 [低][UI] `?hf_endpoint=` URL パラメータおよび設定欄のミラー指定 UI を追加 — 状態: **未着手**
##### T948.2.3 [低][UI] ミラー利用中の出典バッジ表示と既定 HF へ戻すリセットボタンを追加 — 状態: **未着手**

#### T948.3 [中][テスト] ローカル読込・ミラー URL 解決の回帰テスト — 状態: **未着手**
##### T948.3.1 [中][テスト] ローカル `.gguf` 単体・分割 HF フォルダのストリーム変換を `pytest` で検証 — 状態: **未着手**
##### T948.3.2 [低][テスト] ミラー URL 解決と不正スキーム（`javascript:`・`file:` 等）拒否を `pytest` で検証 — 状態: **未着手**
##### T948.3.3 [中][テスト] ファイル選択→OPFS 変換→推論開始までの Playwright E2E テストを追加 — 状態: **未着手**

### T949 [低][UX][Python] チャットメッセージの編集・再生成・会話分岐（ブランチ切替）とシステムプロンプトテンプレート集 — 状態: **未着手**
- 背景: `T915`（会話永続化・マルチスレッド）とは別に、単一会話内でのユーザー発話編集・応答再生成・分岐比較（`< 1/2 >`）および用途別システムプロンプトテンプレート管理が未実装である。

#### T949.1 [低][Python] 会話ツリー（ブランチ）モデルとシリアライズの Python 正本実装 — 状態: **未着手**
##### T949.1.1 [低][Python] 親子ノード ID を持つ会話分岐データ構造とアクティブパス復元を Python 正本で実装 — 状態: **未着手**
##### T949.1.2 [低][Python] ブランチ切替時の Prefix KV 巻き戻し位置計算ロジックを実装 — 状態: **未着手**
##### T949.1.3 [低][Python] 会話ツリーの JSON シリアライズ・旧フラット形式からの自動マイグレーションを実装 — 状態: **未着手**

#### T949.2 [低][UI] 編集・再生成・ブランチ切替 UI とシステムプロンプトテンプレート管理 — 状態: **未着手**
##### T949.2.1 [低][UI] メッセージ単位の編集・再生成ボタンをチャット UI へ追加 — 状態: **未着手**
##### T949.2.2 [低][UI] 分岐ナビゲーション（`< 1/2 >`）とアクティブブランチ切替 UI を実装 — 状態: **未着手**
##### T949.2.3 [低][UI] 翻訳・要約・コードレビュー等のシステムプロンプトテンプレート保存・切替 UI を追加 — 状態: **未着手**

#### T949.3 [低][テスト] 会話分岐・テンプレート適用の単体・E2E テスト — 状態: **未着手**
##### T949.3.1 [低][テスト] 分岐追加・編集・切替・旧形式マイグレーションの `pytest` 単体テストを追加 — 状態: **未着手**
##### T949.3.2 [低][テスト] 編集再生成と `< 1/2 >` ブランチ切替の Playwright E2E を追加 — 状態: **未着手**
##### T949.3.3 [低][テスト] システムプロンプトテンプレートの作成・切替・削除を E2E で検証 — 状態: **未着手**

### T950 [低][API][埋め込み] 外部静的サイト埋め込み用 Web Component（`<pyodide-llm-chat>`）と `iframe` / `postMessage` 安全ブリッジ — 状態: **未着手**
- 背景: `T930`（OpenAI 互換 JS/Python API）に加え、ブログやドキュメント等の外部静的サイトへ 1 タグでローカル LLM チャットを埋め込める Web Component と COI 境界対応 `postMessage` ブリッジを整備する。

#### T950.1 [低][API] `<pyodide-llm-chat>` Web Component と Shadow DOM スタイル隔離 — 状態: **未着手**
##### T950.1.1 [低][UI] 属性（`model`・`system-prompt`・`theme`・`max-tokens`）で設定できる軽量 `<pyodide-llm-chat>` Custom Element と Shadow DOM を実装 — 状態: **未着手**
##### T950.1.2 [低][ビルド] 外部サイト向けの単一 ESM バンドル出力設定を整備 — 状態: **未着手**
##### T950.1.3 [低][ドキュメント] 埋め込みサンプルページと導入ガイドを整備 — 状態: **未着手**

#### T950.2 [低][セキュリティ] `iframe` + `postMessage` オリジン検証付き通信ブリッジ — 状態: **未着手**
##### T950.2.1 [低][Python] `postMessage` の構造化メッセージ契約（要求・ストリーミング・中断・エラー）を Python 正本で定義 — 状態: **未着手**
##### T950.2.2 [低][セキュリティ] 親ページが COI 非対応でも分離動作できるよう厳格な `event.origin` 検証付き `postMessage` ブリッジを実装 — 状態: **未着手**
##### T950.2.3 [低][セキュリティ] 許可オリジンホワイトリスト設定と不正メッセージ破棄ハンドラを実装 — 状態: **未着手**

#### T950.3 [低][テスト] 埋め込み Web Component・オリジン検証の E2E 検証 — 状態: **未着手**
##### T950.3.1 [低][テスト] Shadow DOM 内のスタイル隔離と属性変更リアクティブ反映をテストで検証 — 状態: **未着手**
##### T950.3.2 [低][テスト] 許可外オリジンからの `postMessage` 拒否を Playwright E2E で検証 — 状態: **未着手**
##### T950.3.3 [低][テスト] クロスオリジン `iframe` 経由のストリーミング応答・中断を Playwright E2E で検証 — 状態: **未着手**

### T951 [低][WebGPU][性能] WebGPU 共通 `GPUPipelineLayout` 共有と初回起動パイプライン並列コンパイル最適化（モバイルコールドスタート短縮） — 状態: **未着手**
- 背景: 現行の WebGPU パイプライン生成は個別に `layout: "auto"` を用いており、`createPipelineLayout` の共有や `createComputePipelineAsync` の並列化による初回モデル起動・シェーダコンパイル時間短縮の余地がある。

#### T951.1 [低][WebGPU] バインドグループレイアウト整理と共通 `GPUPipelineLayout` 導入 — 状態: **未着手**
##### T951.1.1 [低][Python] 共通バインドグループ構成（重み・活性・uniform・KV）のレイアウト定義を Python 静的メタ表（`T969` 連携）で整理 — 状態: **未着手**
##### T951.1.2 [低][WebGPU] `device.createPipelineLayout` の共有化を `src/runtime/gpu/` へ導入 — 状態: **未着手**
##### T951.1.3 [低][WebGPU] 個別シェーダのバインドグループ番号整合と `layout: "auto"` 残存箇所の棚卸しを完了 — 状態: **未着手**

#### T951.2 [低][WebGPU] `createComputePipelineAsync` 並列コンパイルと初期化時間計測 — 状態: **未着手**
##### T951.2.1 [低][WebGPU] モデル起動時の `createComputePipelineAsync` 並列コンパイルキュー（同時実行数上限付き）を実装 — 状態: **未着手**
##### T951.2.2 [低][WebGPU] コンパイル失敗時の部分エラー報告と CPU フォールバック整合を実装 — 状態: **未着手**
##### T951.2.3 [低][ベンチマーク] GPU モデル起動時のシェーダコンパイル・パイプライン生成時間（ms）を計測・出力する指標を追加 — 状態: **未着手**

#### T951.3 [低][CI][実機] パイプライン共有の数値一致とコールドスタート短縮実測 — 状態: **未着手**
##### T951.3.1 [低][CI] Dawn CI で `createPipelineLayout` 共有後の全シェーダ数値一致を検証 — 状態: **未着手**
##### T951.3.2 [低][テスト] 並列コンパイルキューの同時実行制御・エラー回復を単体テストで検証 — 状態: **未着手**
##### T951.3.3 [低][実機] iPhone Safari・Android 実機でコールドスタート短縮効果（ms）を実測記録 — 状態: **未着手**

### T952 [低][UI][品質] `src/styles/`（1,166 行・`picker.css` 893 行）の責務分割・Biome CSS リント編入・モバイル幅はみ出し回帰検証 — 状態: **未着手**
- 背景: `src/styles/picker.css` が 893 行に肥大化しており、`biome.json` の検査対象にも `src/styles/*.css` が含まれていない。スタイル保守性とモバイル実機（375px / 390px 幅）の表示品質を底上げする。

#### T952.1 [低][UI][整理] `picker.css` の責務別分割と重複セレクタ整理 — 状態: **未着手**
##### T952.1.1 [低][UI] `src/styles/picker.css`（893 行）から共通 CSS カスタムプロパティとベース規則を分離 — 状態: **未着手**
##### T952.1.2 [低][UI] `picker.css` をカード・フィルタ・詳細パネル・モーダル別ファイルへ分割 — 状態: **未着手**
##### T952.1.3 [低][UI] 4 CSS ファイル間の重複ルール・未使用セレクタを棚卸しし削除 — 状態: **未着手**

#### T952.2 [低][CI] Biome CSS リント編入とテーマ整合整備 — 状態: **未着手**
##### T952.2.1 [低][CI] `biome.json` に `src/styles/**/*.css` を追加し構文・重複プロパティ・未知単位を有効化 — 状態: **未着手**
##### T952.2.2 [低][UI] Biome CSS 指摘を全件解消し `npm run lint` のグリーン通過を確認 — 状態: **未着手**
##### T952.2.3 [低][UI] ダークモード／ライトモードのトークン対照表を整理しコントラスト不足箇所を修正 — 状態: **未着手**

#### T952.3 [低][テスト] モバイル画面幅（375px / 390px）はみ出し・視認性回帰検証 — 状態: **未着手**
##### T952.3.1 [低][テスト] チャット・モデルピッカー・`/benchmark/`・`/decide/` の 375px / 390px 幅で `scrollWidth <= clientWidth` を検証する Playwright テストを追加 — 状態: **未着手**
##### T952.3.2 [低][テスト] ダークモード／ライトモード切替時のコントラスト比・視認性回帰チェックを追加 — 状態: **未着手**
##### T952.3.3 [低][CI] モバイル幅はみ出し検証をブラウザ CI へ編入 — 状態: **未着手**

### T957 [低][アーキテクチャ][推論] DeepSeek 系 Multi-Head Latent Attention（MLA）層の Python 変換・推論・圧縮 KV キャッシュ対応 — 状態: **未着手**
- 背景: DeepSeek-V2 / V3 / R1 系の Multi-Head Latent Attention（MLA）は KV キャッシュを低ランク潜在ベクトルへ圧縮するためブラウザの RAM 制約と相性が極めて良いが、現状変換・推論とも未対応である。

#### T957.1 [低][Python] MLA 層定義・変換・NumPy 参照実装 — 状態: **未着手**
##### T957.1.1 [低][Python] `schema/families.json` と `src/python/convert/families/deepseek_mla.py` に `kv_a_proj_with_mqa`・`kv_b_proj`・decoupled RoPE の変換を追加 — 状態: **未着手**
##### T957.1.2 [低][Python] 圧縮潜在 KV キャッシュのメモリレイアウトと更新規則を `src/python/engine/mla.py` に定義 — 状態: **未着手**
##### T957.1.3 [低][Python] decoupled RoPE＋潜在ベクトル展開による MLA 推論 NumPy 参照実装を完成 — 状態: **未着手**

#### T957.2 [低][WASM][WebGPU] MLA 推論カーネル統合 — 状態: **未着手**
##### T957.2.1 [低][WASM] 既存 WASM SIMD GEMV / FlashAttention カーネルへ MLA 低ランク投影経路を接続 — 状態: **未着手**
##### T957.2.2 [低][WASM] WASM 側の圧縮潜在 KV 読み出し・展開パスを実装 — 状態: **未着手**
##### T957.2.3 [低][WebGPU] WebGPU Attention パスへ MLA 圧縮 KV 読み出し対応を追加 — 状態: **未着手**

#### T957.3 [低][テスト][ベンチマーク] MLA 数値一致と KV メモリ削減効果検証 — 状態: **未着手**
##### T957.3.1 [低][テスト] 小規模ダミー MLA モデルでの変換→NumPy 参照数値一致 `pytest` を追加 — 状態: **未着手**
##### T957.3.2 [低][テスト] WASM / WebGPU 経路の NumPy 参照対比数値一致テストを追加 — 状態: **未着手**
##### T957.3.3 [低][ベンチマーク] 標準 GQA 対比の KV メモリ削減率を自動計測し記録 — 状態: **未着手**

### T958 [低][音声][Python] 完全オフライン音声文字起こし（Whisper / Moonshine Encoder-Decoder ASR）の Python 変換・推論・字幕生成対応 — 状態: **未着手**
- 背景: `T934`（Web Speech API）はブラウザのクラウド音声認識に依存し、`T945` は Gemma 4 マルチモーダル入力向けである。音声データを端末外へ一切送らずに文字起こし・字幕（`.srt`/`.vtt`）生成できる軽量 ASR（Whisper tiny/base・Moonshine）経路を整備する。

#### T958.1 [低][Python] Whisper / Moonshine 変換器と Encoder-Decoder ASR 推論エンジン — 状態: **未着手**
##### T958.1.1 [低][Python] Whisper / Moonshine 重み変換器（`convert/families/whisper.py`）と対数メル入力前処理を実装 — 状態: **未着手**
##### T958.1.2 [低][Python] Audio Encoder と Cross-Attention Decoder の推論本体を `src/python/engine/asr.py` に実装 — 状態: **未着手**
##### T958.1.3 [低][Python] タイムスタンプトークン復号と `.srt`/`.vtt` セグメント整形を実装 — 状態: **未着手**

#### T958.2 [低][UX] ブラウザ録音・音声ファイル文字起こしと `.srt`/`.vtt` 書き出し — 状態: **未着手**
##### T958.2.1 [低][UI] 音声ファイルドロップ／マイク録音からオフライン文字起こしを実行する UI を実装 — 状態: **未着手**
##### T958.2.2 [低][UI] タイムスタンプ付きテキスト表示と `.srt`/`.vtt` 字幕ダウンロードを実装 — 状態: **未着手**
##### T958.2.3 [低][連携] 生成した `.srt`/`.vtt` を `T955`（構造化ドキュメント翻訳）へ直接引き渡す連携導線を追加 — 状態: **未着手**

#### T958.3 [低][テスト] ASR 変換・タイムスタンプ精度・字幕連携の検証 — 状態: **未着手**
##### T958.3.1 [低][テスト] 合成音声／短尺フィクスチャでの文字起こし・タイムスタンプ復号を `pytest` で検証 — 状態: **未着手**
##### T958.3.2 [低][テスト] 生成された `.srt`/`.vtt` 形式の構文妥当性と時間単調増加を `pytest` で検証 — 状態: **未着手**
##### T958.3.3 [低][テスト] 音声投入→字幕生成→`T955` 引き渡しフローの統合テストを追加 — 状態: **未着手**

### T960 [低][アーキテクチャ][Python] Llama 4（iRoPE・Chunked Attention・MoE Shared Expert）の Python 変換・推論対応 — 状態: **未着手**
- 背景: `schema/families.json` 現行 25 家族に Llama 4（`llama4_text`: Interleaved RoPE / NoPE 層・Chunked Local Attention・Shared + Routed MoE）が未収録であり、将来の中・小型派生モデル受け入れ準備を整える。

#### T960.1 [低][Python] Llama 4 スキーマ登録と変換器実装 — 状態: **未着手**
##### T960.1.1 [低][Python] `schema/families.json` に `llama4_text` 家族定義と iRoPE / Chunked Attention メタ項目を追加 — 状態: **未着手**
##### T960.1.2 [低][Python] `src/python/convert/families/llama4.py` に NoPE 層フラグ・Chunked Local Attention 重み変換を実装 — 状態: **未着手**
##### T960.1.3 [低][Python] Shared Expert + Routed MoE 重み変換とテンソル配置を実装 — 状態: **未着手**

#### T960.2 [低][Python] Llama 4 推論経路（NoPE・温度スケーリング・Shared MoE）実装 — 状態: **未着手**
##### T960.2.1 [低][Python] `engine/layers.py` へ NoPE 層（RoPE バイパス）と長文温度スケーリング Attention を実装 — 状態: **未着手**
##### T960.2.2 [低][Python] Chunked Local Attention マスク処理を `engine/layers.py` へ実装 — 状態: **未着手**
##### T960.2.3 [低][Python] Shared Expert と Routed MoE 出力の合算経路を実装 — 状態: **未着手**

#### T960.3 [低][テスト][ドキュメント] 合成 Llama 4 チェックポイント検証と対応表更新 — 状態: **未着手**
##### T960.3.1 [低][テスト] 小規模合成 Llama 4 チェックポイントによる変換→NumPy 推論 `pytest` を追加 — 状態: **未着手**
##### T960.3.2 [低][テスト] WASM / WebGPU 推論の数値一致契約テストを追加 — 状態: **未着手**
##### T960.3.3 [低][ドキュメント] `docs/notes/adding/family.md` と対応家族表を最新化 — 状態: **未着手**

### T961 [低][アーキテクチャ][Python] 定数メモリ RNN アーキテクチャ（RWKV-7 Goose）の Python 変換・推論対応 — 状態: **未着手**
- 背景: RWKV-7（Goose）は KV キャッシュを持たず状態サイズがコンテキスト長に依存しない（$O(1)$ メモリ）ため、iPhone Safari や 4 GB Chromebook の長文処理と相性が良い。

#### T961.1 [低][Python] RWKV-7 変換器と状態遷移 NumPy 参照実装 — 状態: **未着手**
##### T961.1.1 [低][Python] `schema/families.json` と `src/python/convert/families/rwkv7.py` に RWKV-7 重み変換・状態レイアウト定義を追加 — 状態: **未着手**
##### T961.1.2 [低][Python] 時間混合（Generalized Delta Rule 状態更新）を `src/python/engine/rwkv7.py` に実装 — 状態: **未着手**
##### T961.1.3 [低][Python] チャネル混合と定数サイズ状態保持クラスを `src/python/engine/rwkv7.py` に実装 — 状態: **未着手**

#### T961.2 [低][WASM] 状態更新カーネル統合とランタイム接続 — 状態: **未着手**
##### T961.2.1 [低][WASM] `kernels/kernel/stateful.ts` の状態更新カーネルへ RWKV-7 時間混合ステップを統合 — 状態: **未着手**
##### T961.2.2 [低][ランタイム] 状態サイズ $O(1)$ モデル向けのメモリ見積もりと非巻き戻し判定をランタイムへ結線 — 状態: **未着手**
##### T961.2.3 [低][Python] RWKV-7 状態スナップショットの保存・復元フックを整備 — 状態: **未着手**

#### T961.3 [低][テスト][ベンチマーク] 数値一致・長文定数メモリ検証と計測 — 状態: **未着手**
##### T961.3.1 [低][テスト] 小規模ダミー RWKV-7 モデルの変換→NumPy / WASM 参照数値一致 `pytest` を追加 — 状態: **未着手**
##### T961.3.2 [低][テスト] 4,096 トークン超の連続生成で追加 KV メモリ増加が 0 であることを自動検証 — 状態: **未着手**
##### T961.3.3 [低][ベンチマーク] 長文生成時の定数メモリ・tok/s 推移を計測し Transformer 系と比較記録 — 状態: **未着手**

### T962 [低][Python][量子化] Python 正本による重要度行列（`imatrix`）キャリブレーション量子化 — 状態: **未着手**
- 背景: 現行 `scripts/quantize.py` および `src/python/convert/` は一様な行単位最大値量子化のみを行っており、低ビット（Q4_K・int6・3 値・1-bit）での活性分布を考慮した重要度重み付き量子化（`imatrix`）が未実装である。

#### T962.1 [低][Python] キャリブレーション活性統計収集と `imatrix` パーサ — 状態: **未着手**
##### T962.1.1 [低][Python] キャリブレーションコーパスから各線形層入力の二乗平均（$E[x^2]$）を集計・保存する `scripts/calc_imatrix.py` を実装 — 状態: **未着手**
##### T962.1.2 [低][Python] `llama.cpp` 互換 `.imatrix` バイナリの読み込みパーサを実装 — 状態: **未着手**
##### T962.1.3 [低][Python] レイヤー名マッピング・欠損層フォールバックの安全ハンドリングを実装 — 状態: **未着手**

#### T962.2 [低][Python] `imatrix` 重み付き量子化パイプライン組み込み — 状態: **未着手**
##### T962.2.1 [低][Python] `src/python/convert/superblocks.py` に重要度重み付きスケール最適化（Q4_K / int6）を追加 — 状態: **未着手**
##### T962.2.2 [低][Python] 3 値・1-bit 量子化パスへ `imatrix` 重み付き閾値探索オプションを追加 — 状態: **未着手**
##### T962.2.3 [低][Python] `scripts/quantize.py` へ `--imatrix <path>` CLI オプションを結線 — 状態: **未着手**

#### T962.3 [低][テスト][評価] `imatrix` 整合テストと品質改善計測 — 状態: **未着手**
##### T962.3.1 [低][テスト] 合成アクティベーションとダミー `.imatrix` バイナリの読込・集計 `pytest` を追加 — 状態: **未着手**
##### T962.3.2 [低][テスト] `imatrix` 重み適用後の量子化・逆量子化整合とエラー削減を `pytest` で検証 — 状態: **未着手**
##### T962.3.3 [低][評価] `T923` 品質回帰ベンチで `imatrix` 有無の Perplexity・日本語タスク改善幅を計測・記録 — 状態: **未着手**

### T963 [低][Python][検索] ローカル RAG 精度向上（Python BM25＋ベクトル Hybrid 検索 RRF と軽量 Cross-Encoder Reranker） — 状態: **未着手**
- 背景: `T928`（埋め込み＋コサイン類似度 RAG）だけでは固有名詞・型番・日本語複合語の完全一致検索や上位候補の精密再順位付けに限界がある。

#### T963.1 [低][Python] Python BM25 インデックスと Reciprocal Rank Fusion（RRF） — 状態: **未着手**
##### T963.1.1 [低][Python] 日本語文字 N-gram・英語空白トークン対応の軽量 BM25 検索器を `src/python/engine/rag_hybrid.py` に実装 — 状態: **未着手**
##### T963.1.2 [低][Python] BM25 と密ベクトル検索の Reciprocal Rank Fusion（RRF）統合ロジックを実装 — 状態: **未着手**
##### T963.1.3 [低][Python] 固有名詞ブースト・重みパラメータ（`alpha` / `k`）調整 API を整備 — 状態: **未着手**

#### T963.2 [低][Python][UI] 軽量 Cross-Encoder Reranker 対応と検索モード切替 UI — 状態: **未着手**
##### T963.2.1 [低][Python] 軽量 Cross-Encoder Reranker（`bge-reranker` / `jina-reranker` 系）のスコア算出を Python で実装 — 状態: **未着手**
##### T963.2.2 [低][Python] 上位 K 件再順位付けパイプラインと遅延予算（上限件数）制御を実装 — 状態: **未着手**
##### T963.2.3 [低][UI] RAG 設定で「ベクトルのみ / Hybrid (BM25+Vector) / Reranker 有効」を切替可能にする — 状態: **未着手**

#### T963.3 [低][テスト] Hybrid 検索・Reranker 精度と遅延の検証 — 状態: **未着手**
##### T963.3.1 [低][テスト] 日本語・英語混在文書セットで単一ベクトル検索対比の MRR / Recall@5 向上を `pytest` で検証 — 状態: **未着手**
##### T963.3.2 [低][テスト] Reranker 有効時の順位改善とスコア単調性を `pytest` で検証 — 状態: **未着手**
##### T963.3.3 [低][ベンチマーク] チャンク数別（100 / 1,000 件）の BM25・RRF・Reranker レイテンシを計測 — 状態: **未着手**

### T964 [低][Python][エコシステム] Model Context Protocol（MCP）連携（ローカル推論・翻訳の MCP サーバ公開と CLI 側 MCP ツール接続） — 状態: **未着手**
- 背景: `T935`（`python -m pyodide_llm` CLI）や `T944`（汎用 Tool Calling）を外部エージェント環境と疎結合に連携できるよう、標準 JSON-RPC ベースの MCP（stdio）入出力を Python で整備する。

#### T964.1 [低][Python] `pyodide-llm` ローカル MCP サーバ（stdio）実装 — 状態: **未着手**
##### T964.1.1 [低][Python] JSON-RPC 2.0 over stdio の軽量 MCP サーバ骨格（`python -m pyodide_llm.mcp`）を実装 — 状態: **未着手**
##### T964.1.2 [低][Python] `generate`・`translate`・`embed`・`decide` を MCP ツールおよび入力 JSON Schema として登録 — 状態: **未着手**
##### T964.1.3 [低][Python] キャンセル通知・構造化エラーコード返却を MCP サーバへ実装 — 状態: **未着手**

#### T964.2 [低][Python] CLI 側からの外部 MCP ツールサーバ接続 — 状態: **未着手**
##### T964.2.1 [低][Python] 外部 MCP サーバ（stdio サブプロセス）への接続・ライフサイクル管理クライアントを実装 — 状態: **未着手**
##### T964.2.2 [低][Python] 外部 MCP ツール一覧を `T944`（Tool Calling）スキーマへ変換・ディスパッチするアダプタを実装 — 状態: **未着手**
##### T964.2.3 [低][セキュリティ] 許可ツールホワイトリストと実行前確認オプションを CLI 側クライアントへ実装 — 状態: **未着手**

#### T964.3 [低][テスト][ドキュメント] MCP 契約検証と導入ドキュメント整備 — 状態: **未着手**
##### T964.3.1 [低][テスト] MCP `initialize` / `tools/list` / `tools/call` 往復の `pytest` 契約テストを追加 — 状態: **未着手**
##### T964.3.2 [低][テスト] モック MCP サーバを用いた CLI 側ツール呼び出し往復・タイムアウト処理を `pytest` で検証 — 状態: **未着手**
##### T964.3.3 [低][ドキュメント] MCP 連携設定例とセキュリティ境界（許可ツール明示）をドキュメント化 — 状態: **未着手**

### T965 [低][信頼性][サポート] プライバシー保護付き 1 クリック診断レポート（端末・WebGPU・OPFS・エラーログ JSON）書き出し — 状態: **未着手**
- 背景: 実機不具合報告（iPhone Safari・Android Chrome・Chromebook）時にユーザーが手作業でコンソールログやアダプタ上限を収集している。会話本文を一切含めない安全な診断 JSON を 1 クリックで出力できるようにする。

#### T965.1 [低][Python][ランタイム] 匿名化診断スキーマ定義とリングバッファ収集 — 状態: **未着手**
##### T965.1.1 [低][Python] 診断 JSON スキーマ（UA・COI・WASM・WebGPU limits・OPFS・モデル ID・直近エラー 50 件）を Python 正本で定義 — 状態: **未着手**
##### T965.1.2 [低][Python] プロンプト本文・HF トークン・ローカルパスを自動除外／マスクする匿名化フィルタを実装 — 状態: **未着手**
##### T965.1.3 [低][ランタイム] Worker／UI の非致命エラーと初期化タイムラインを軽量リングバッファへ記録 — 状態: **未着手**

#### T965.2 [低][UI] 1 クリックコピー／JSON ダウンロード UI 実装 — 状態: **未着手**
##### T965.2.1 [低][UI] 設定パネルに「診断レポートをコピー」・「JSON 保存」ボタンを追加 — 状態: **未着手**
##### T965.2.2 [低][UI] 致命エラーバナーへ診断レポート採取ショートカットとプレビュー確認モーダルを追加 — 状態: **未着手**
##### T965.2.3 [低][UI] 匿名化対象（会話本文・トークン除外済み）の明示説明ラベルを併記 — 状態: **未着手**

#### T965.3 [低][テスト] 個人情報非混入と採取フローの回帰検証 — 状態: **未着手**
##### T965.3.1 [低][テスト] 匿名化フィルタがユーザー発話・`hf_...` トークン・ローカルパスを完全除去することを `pytest` で検証 — 状態: **未着手**
##### T965.3.2 [低][テスト] リングバッファ上限超過時の FIFO 破棄とメモリ上限遵守を単体テストで検証 — 状態: **未着手**
##### T965.3.3 [低][テスト] エラー発生→リングバッファ採取→匿名化→JSON 出力の E2E 検証を追加 — 状態: **未着手**

### T966 [終盤][Python優先][設計] 全コードベース棚卸し・Python／WASM・WGSL・TS 境界明文化とドキュメント整合 — 状態: **未着手**
- 背景: 本リポジトリ（`pyodide-llm`）は「速度を少し犠牲にできる部分はすべて Python、真の計算ホットパス（WASM SIMD・WebGPU/WGSL・1 トークン実行ループ）と最小限のブラウザ／Worker／UI 接着のみ TypeScript」が基本方針（`AGENTS.md`）。後続の `T967`〜`T971` の基準となる分類と境界を最初に確定する。

#### T966.1 [終盤][監査] 全 TS ファイルのホットパス／非ホットパス分類と境界明文化 — 状態: **未着手**
##### T966.1.1 [終盤][監査] `src/`・`scripts/`・`tests/` の全 TS ファイルと `src/python/` の重複・速度影響一覧を作成 — 状態: **未着手**
##### T966.1.2 [終盤][設計] Python 正本領域と WASM/WGSL/最小 TS 領域の境界ルールを `AGENTS.md`・`docs/architecture.md` へ明文化 — 状態: **未着手**
##### T966.1.3 [終盤][テスト] 境界ルール違反（重複非ホットパス TS 新設）を検知する静的チェック仕様を策定 — 状態: **未着手**

#### T966.2 [終盤][Python] `/decide/` ロジックの `decide.py` 正本化 — 状態: **未着手**
##### T966.2.1 [終盤][Python] `src/page/decide.tsx`（198 行）のプロンプト構築・結果パース・検証ロジックを `src/python/engine/decide.py` 正本へ移行 — 状態: **未着手**
##### T966.2.2 [終盤][整理] `src/page/decide.tsx` を純粋な描画専用コンポーネントへ縮退 — 状態: **未着手**
##### T966.2.3 [終盤][テスト] `decide.py` 単体 `pytest` と `/decide/` UI 契約テストの通過を確認 — 状態: **未着手**

#### T966.3 [終盤][ドキュメント] 方針整合・境界チェック導入 — 状態: **未着手**
##### T966.3.1 [終盤][ドキュメント] `README.md`・`docs/architecture.md` の「Pyodide-zero」前提表現を Python 優先方針へ整合更新 — 状態: **未着手**
##### T966.3.2 [終盤][ドキュメント] `docs/performance.md`・`docs/webgpu.md` の前提表現を Python 優先方針へ整合更新 — 状態: **未着手**
##### T966.3.3 [終盤][CI] 境界ルール違反検知チェックを `pytest` / CI へ編入 — 状態: **未着手**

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
##### T972.2.3 [終盤][整理] `src/benchmark/` の TS 層を DOM イベント受信と Python 計画実行ディスパッチのみへ縮退 — 状態: **未着手**

#### T972.3 [終盤][テスト] 3 モードベンチマーク出力一致・回帰検証 — 状態: **未着手**
##### T972.3.1 [終盤][テスト] `src/python/benchmark/` の計画生成・速度比算出・合否判定を `pytest` で検証 — 状態: **未着手**
##### T972.3.2 [終盤][テスト] `/benchmark/?run=quick`・`standard`・`full` の出力 JSON スキーマ完全一致を確認 — 状態: **未着手**
##### T972.3.3 [終盤][テスト] ブラウザ E2E でセクション完走・進捗更新・コピー出力の回帰なしを確認 — 状態: **未着手**

### T973 [終盤][Python][ストレージ] OPFS/Cache メタ管理・配置戦略・ソース解決・エラー分類（`src/runtime/kept/` 666 行・`worker/sources.ts` 342 行・`failure.ts` 等）の Python 正本化 — 状態: **未着手**
- 背景: `src/runtime/kept/`（`opfs.ts` 530 行・`cache.ts` 85 行・`place.ts` 51 行）・`worker/sources.ts`（342 行）・`failure.ts`・`updated.ts` に含まれるキャッシュ鍵設計・バージョン失効・配置計画・HF Range URL 解決・エラー分類はすべて非ホットパスであり Python 正本化できる。

#### T973.1 [終盤][Python] OPFS / CacheStorage メタデータ・配置・失効判定の Python 化 — 状態: **未着手**
##### T973.1.1 [終盤][Python] OPFS マニフェスト索引・キャッシュ鍵・容量配分ロジックを `src/python/engine/storage_plan.py` へ集約 — 状態: **未着手**
##### T973.1.2 [終盤][Python] バージョン失効・GC 候補選定ロジックを Python 正本へ集約 — 状態: **未着手**
##### T973.1.3 [終盤][整理] `src/runtime/kept/*.ts` を OPFS / CacheStorage ブラウザハンドル I/O のみの薄いグルーへ縮小 — 状態: **未着手**

#### T973.2 [終盤][Python] ソース URL 解決・エラー分類（`worker/sources.ts`・`failure.ts`・`updated.ts`）の Python 化 — 状態: **未着手**
##### T973.2.1 [終盤][Python] `worker/sources.ts` の HF リポジトリ解決・ファイルリスト生成を Python 正本へ移行 — 状態: **未着手**
##### T973.2.2 [終盤][Python] `failure.ts` の HTTP エラー／OOM 原因分類メッセージを Python 正本へ移行 — 状態: **未着手**
##### T973.2.3 [終盤][Python] `updated.ts` の版比較・キャッシュ鮮度判定を Python 正本へ移行 — 状態: **未着手**

#### T973.3 [終盤][テスト] ストレージ計画・ソース解決の回帰検証 — 状態: **未着手**
##### T973.3.1 [終盤][テスト] `storage_plan.py` のキャッシュ鍵・失効判定・GC 選定を `pytest` で検証 — 状態: **未着手**
##### T973.3.2 [終盤][テスト] HF URL 解決・エラー分類メッセージの `pytest` 単体テストを追加 — 状態: **未着手**
##### T973.3.3 [終盤][テスト] `kept-check`・`updated-check`・`sources` 契約テストを Python 構成へ整合化 — 状態: **未着手**

### T974 [終盤][Python][テスト] ベンチマーク・評価テストハーネス（`tests/bench/` 36 本 5,368 行・`tests/eval/` TS/SH 183 行）の `pytest` 統一 — 状態: **未着手**
- 背景: `tests/bench/`（36 ファイル 5,368 行）と `tests/eval/`（`perplexity.ts`・`document_measure.ts`・`wllama_*.sh` 計 183 行）は実行オーケストレーション・数値比較・表フォーマット検証が中心であり、Python（`pytest`）へ統一することで評価基盤を一本化できる。

#### T974.1 [終盤][Python] `tests/bench/` 計画・表検証系の `pytest` 移行 — 状態: **未着手**
##### T974.1.1 [終盤][Python] `tests/bench/` のテーブル整形・セクション出力検証（`sections.ts`・`summary.ts`・`warnings.ts`）を `pytest` へ移行 — 状態: **未着手**
##### T974.1.2 [終盤][Python] デバイス計画・`gpuplan.ts`・`bench-info-check.ts`・`bench-features-check.ts` を `pytest` へ移行 — 状態: **未着手**
##### T974.1.3 [終盤][整理] 移行済み計画・表検証 TS テストを削除し `pytest` 通過を確認 — 状態: **未着手**

#### T974.2 [終盤][Python] `tests/bench/` カーネル計測ラッパと `tests/eval/` の Python 統一 — 状態: **未着手**
##### T974.2.1 [終盤][Python] カーネル計測ラッパ（`saluki-kernel-bench`・`ternary-bench`・`sample-bench` 等）の集計・判定を Python へ移行 — 状態: **未着手**
##### T974.2.2 [終盤][Python] `tests/eval/` の `perplexity.ts`・`document_measure.ts` を Python 評価モジュールへ統合 — 状態: **未着手**
##### T974.2.3 [終盤][Python] `wllama_native.sh`・`wllama_flags.sh` を Python ラッパへ置換 — 状態: **未着手**

#### T974.3 [終盤][CI][整理] 旧 TS/SH 撤去と CI / Makefile 切替 — 状態: **未着手**
##### T974.3.1 [終盤][整理] 移行完了した `tests/bench/`・`tests/eval/` 旧 TS/SH ファイルを削除 — 状態: **未着手**
##### T974.3.2 [終盤][CI] `Makefile`・`package.json`・CI ワークフローを `pytest` 呼び出しへ切替 — 状態: **未着手**
##### T974.3.3 [終盤][テスト] 移行前後でベンチ・評価カバレッジの欠落がないことを確認 — 状態: **未着手**

### T975 [終盤][Python][E2E] ブラウザ E2E・GPU 検算ハーネス・共通テストライブラリ（`tests/browser/`・`tests/page/`・`tests/gpu-check/`・`tests/lib/` 計 66 本 9,497 行）の Python 移行 — 状態: **未着手**
- 背景: Playwright Python（`pytest-playwright`）を活用すれば、`tests/browser/`（2,902 行）・`tests/page/`（2,107 行）・`tests/gpu-check/`（2,517 行）・`tests/lib/`（1,971 行）の計 9,497 行を Python テスト基盤へ統一できる。

#### T975.1 [終盤][Python] `tests/lib/`（27 本 1,971 行）と `tests/gpu-check/`（11 本 2,517 行）の Python 統一 — 状態: **未着手**
##### T975.1.1 [終盤][Python] `tests/lib/` の静的サーバ・スクリーンショット・待機・進行監視ヘルパを `tests/lib/*.py` へ統合 — 状態: **未着手**
##### T975.1.2 [終盤][Python] `tests/gpu-check/` の参照モデル・合否判定（`reference.ts`・`verdicts.ts`・`models.ts`）を Python へ移行 — 状態: **未着手**
##### T975.1.3 [終盤][テスト] 移行した Python ヘルパ・検算ロジックの単体テスト通過と重複 TS 削除を確認 — 状態: **未着手**

#### T975.2 [終盤][Python] `tests/browser/`（17 本 2,902 行）と `tests/page/`（11 本 2,107 行）の Playwright Python 化 — 状態: **未着手**
##### T975.2.1 [終盤][Python] `tests/browser/`（`e2e.ts`・`updated-in-browser.ts` 等 17 本）を `pytest` + Playwright Python へ段階移行 — 状態: **未着手**
##### T975.2.2 [終盤][Python] `tests/page/`（`page-27b*.ts` 等 11 本）を Playwright Python へ移行 — 状態: **未着手**
##### T975.2.3 [終盤][整理] 移行済みの旧 TS/SH ブラウザテストを削除し重複フィクスチャを整理 — 状態: **未着手**

#### T975.3 [終盤][CI] Playwright Python CI 切替と 3 ブラウザ回帰確認 — 状態: **未着手**
##### T975.3.1 [終盤][CI] `browsers.yml`・`gpu-prompt.yml` 等のブラウザ E2E ワークフローを `pytest-playwright` ランナーへ切替 — 状態: **未着手**
##### T975.3.2 [終盤][CI] Chromium・Firefox・WebKit 3 ブラウザでの E2E グリーン通過を確認 — 状態: **未着手**
##### T975.3.3 [終盤][ドキュメント] `docs/agents/verification.md` の E2E 実行手順を Playwright Python へ更新 — 状態: **未着手**

### T976 [終盤][Python][テスト] ランタイム・GPU・Worker・Fakes テスト群（`tests/runtime/`・`tests/gpu/`・`tests/worker/`・`tests/fakes/`・`tests/unchanged/` 等 116 本約 22,746 行）の `pytest` 移行 — 状態: **未着手**
- 背景: `T967`〜`T973` でランタイム・Worker・GPU 計画の正本が Python へ移るのに伴い、対応する 22,746 行の TS テスト・フェイク群も `pytest` へ移行し、TS 側は最小限のブラウザグルー試験のみ残す。

#### T976.1 [終盤][Python] `tests/fakes/`（1,094 行）・`tests/runtime/`（7,257 行）の `pytest` 化 — 状態: **未着手**
##### T976.1.1 [終盤][Python] `tests/fakes/`（`gpu-answers`・`gpu-model`・`gpu-plans`・`webgpu`）のフェイク定義を Python フィクスチャへ移行 — 状態: **未着手**
##### T976.1.2 [終盤][Python] `tests/runtime/` のうち Python 化済みロジック検証を `pytest` へ段階移行 — 状態: **未着手**
##### T976.1.3 [終盤][整理] 移行完了した `tests/fakes/`・`tests/runtime/` 重複 TS テストを削除 — 状態: **未着手**

#### T976.2 [終盤][Python] `tests/worker/`（4,005 行）・`tests/worker-sink/`（925 行）の `pytest` 化 — 状態: **未着手**
##### T976.2.1 [終盤][Python] `tests/worker/` の状態機械・ロード計画・変換進行テストを `pytest` へ移行 — 状態: **未着手**
##### T976.2.2 [終盤][Python] `tests/worker-sink/` のストリーム・シンク出力検証を `pytest` へ移行 — 状態: **未着手**
##### T976.2.3 [終盤][整理] Worker 接着固有の最小 TS 契約テストのみ残し重複 TS テストを削除 — 状態: **未着手**

#### T976.3 [終盤][Python] `tests/gpu/`・`gpu-part/`・`gpu-default/`・`unchanged/`・`page-parts/`（計 9,465 行）の整理と `pytest` 化 — 状態: **未着手**
##### T976.3.1 [終盤][Python] 適合判定・選択・トークン計画（`tests/gpu/`・`gpu-part/`・`gpu-default/`）を `pytest` へ移行 — 状態: **未着手**
##### T976.3.2 [終盤][Python] 回帰不変（`tests/unchanged/`）・ページ部分試験（`tests/page-parts/`）を `pytest` へ移行 — 状態: **未着手**
##### T976.3.3 [終盤][テスト] WebGPU コマンドエンコード直結の最小 TS テストのみ残し全テスト実行時間短縮を確認 — 状態: **未着手**

### T977 [終盤][Python][テスト] スモーク・カーネル参照検証・ツリー検査（`tests/smoke/`・`tests/kernels/`・`tests/kernels-browser/`・`tests/tree.ts` 計 33 本約 7,951 行）の Python 参照正本化 — 状態: **未着手**
- 背景: `tests/tree.ts`（168 行）は `tests/tree.py` と重複しており、`tests/kernels/`（5,194 行）・`tests/smoke/`（1,433 行）の参照計算・期待値生成も Python 正本と重複している。

#### T977.1 [終盤][Python] `tests/tree.ts`・`tests/types.ts`・`tests/smoke/` の Python 統一 — 状態: **未着手**
##### T977.1.1 [終盤][Python] `tests/tree.ts` を `tests/tree.py` へ一本化し重複ツリー検査コードを削除 — 状態: **未着手**
##### T977.1.2 [終盤][Python] `tests/smoke/`（`core.ts`・`options.ts`・`kernels.ts` 1,433 行）の期待値・シナリオ検証を Python スモークテストへ移行 — 状態: **未着手**
##### T977.1.3 [終盤][テスト] 移行後のスモーク・ツリー検査が CI で完全再現することを確認 — 状態: **未着手**

#### T977.2 [終盤][Python] `tests/kernels/`（5,194 行）・`tests/kernels-browser/`（1,003 行）の参照計算 Python 正本化 — 状態: **未着手**
##### T977.2.1 [終盤][Python] `ternary-forms.ts`・`nextgen-gpu-check.ts` 等の参照数学・テストベクタ生成を Python（NumPy）へ集約 — 状態: **未着手**
##### T977.2.2 [終盤][整理] WASM バイナリ実行のみ薄いランナーへ分離し重複 TS 参照計算を削除 — 状態: **未着手**
##### T977.2.3 [終盤][Python] ブラウザ側カーネル検証（`tests/kernels-browser/`）の期待値照合を Python へ統一 — 状態: **未着手**

#### T977.3 [終盤][CI][テスト] 全カーネル数値照合・CI 統合確認 — 状態: **未着手**
##### T977.3.1 [終盤][テスト] `pytest` で全カーネル（Q8_0・Q4_K・MXFP4・3 値・FlashAttention）の数値照合通過を確認 — 状態: **未着手**
##### T977.3.2 [終盤][CI] `tests.yml` のカーネル検証ジョブを Python 正本ランナーへ切替 — 状態: **未着手**
##### T977.3.3 [終盤][整理] 旧 TS 参照計算・重複ヘルパを完全撤去 — 状態: **未着手**

### T978 [終盤][Python][UI] UI 状態・ピッカー検索フィルタ・ストリーム状態還元・Markdown 前処理（`src/page/` 残余非描画ロジック約 1,426 行）の Python 正本化 — 状態: **未着手**
- 背景: `T971.2.1`（9 本約 814 行）の外側に残る `ModelPickerFilters.tsx`（264 行）・`picker-state.ts`（86 行）・`choose.ts`（218 行）・`list.ts`（216 行）・`receiver.ts`（291 行）・`remembered.ts`（110 行）・`markdown-enhance.ts`（167 行）・`markdown.ts`（74 行）の非 DOM 状態計算を Python へ寄せ、Preact 側を純粋描画層とする。

#### T978.1 [終盤][Python] モデルピッカー検索・フィルタ・互換スコア計算の Python 化 — 状態: **未着手**
##### T978.1.1 [終盤][Python] 237 モデルの検索・絞り込み・ソート・互換判定ロジックを `src/python/ui/picker.py` へ移行 — 状態: **未着手**
##### T978.1.2 [終盤][整理] `ModelPicker.tsx`・`ModelPickerFilters.tsx`・`picker-state.ts` を Python 計算結果の描画のみへ簡素化 — 状態: **未着手**
##### T978.1.3 [終盤][整理] `choose.ts`・`list.ts` の選択ロジックを Python 側へ寄せ薄い状態バインドへ縮小 — 状態: **未着手**

#### T978.2 [終盤][Python] ストリームイベント還元・Markdown/数式前処理の Python 化 — 状態: **未着手**
##### T978.2.1 [終盤][Python] `receiver.ts`・`remembered.ts` のストリームメッセージ状態還元を Python へ移行 — 状態: **未着手**
##### T978.2.2 [終盤][Python] `markdown.ts`・`markdown-enhance.ts` のコードブロック／数式前処理を Python へ移行 — 状態: **未着手**
##### T978.2.3 [終盤][整理] DOM 挿入・イベント登録のみ TS 側へ残し非 DOM 変換コードを撤去 — 状態: **未着手**

#### T978.3 [終盤][テスト] UI 状態還元・ピッカー検索・XSS 境界の検証 — 状態: **未着手**
##### T978.3.1 [終盤][テスト] `pytest` で 237 モデル検索・絞り込み・ソートの決定論的単体テストを追加 — 状態: **未着手**
##### T978.3.2 [終盤][テスト] `pytest` でストリーム状態遷移・Markdown 前処理・XSS 境界を検証 — 状態: **未着手**
##### T978.3.3 [終盤][テスト] ピッカー UI 契約テスト・チャット E2E の通過を確認 — 状態: **未着手**

### T979 [終盤][Python][WebGPU] `src/runtime/gpu/` ロード時バッファ配置・Vision パッチ計画・アダプタ能力判定（非実行部約 1,410 行）の Python 計画正本化 — 状態: **未着手**
- 背景: `T969.2`（静的メタ表 541 行）の外側に残る `gpu/weights.ts`（496 行）・`gpu/vision.ts`（557 行）・`gpu/device.ts`（357 行）のうち、ロード時や画像 1 枚ごとに行うバッファオフセット計算・パッチ分割計画・アダプタ上限判定はホットパスではなく Python 正本で決定論的に計算できる。

#### T979.1 [終盤][Python] GPU 重みバッファレイアウトとアダプタ能力判定の Python 化 — 状態: **未着手**
##### T979.1.1 [終盤][Python] `gpu/weights.ts` のバッファ分割・256B アラインメント・オフセット表生成を Python へ移行 — 状態: **未着手**
##### T979.1.2 [終盤][Python] `gpu/device.ts` のアダプタ能力・上限分類ロジックを Python へ移行 — 状態: **未着手**
##### T979.1.3 [終盤][整理] TS 側 `gpu/weights.ts`・`gpu/device.ts` を Python 計画表に従う `createBuffer` / `writeBuffer` 実行のみへ縮退 — 状態: **未着手**

#### T979.2 [終盤][Python] `gpu/vision.ts` の Vision パッチ計画・タイル配置計算の Python 化 — 状態: **未着手**
##### T979.2.1 [終盤][Python] `gpu/vision.ts` の画像グリッド分割・パッチ位置埋め込み計画を `src/python/engine/mmproj.py` へ集約 — 状態: **未着手**
##### T979.2.2 [終盤][Python] タイル別バッファオフセットと作業量見積もりを Python 計画表へ出力 — 状態: **未着手**
##### T979.2.3 [終盤][整理] TS 側 `gpu/vision.ts` を計画表に基づくテクスチャ／バッファ転送とシェーダ起動のみへ簡素化 — 状態: **未着手**

#### T979.3 [終盤][テスト][CI] GPU 計画表の整合性と Dawn 数値一致確認 — 状態: **未着手**
##### T979.3.1 [終盤][テスト] 256B アラインメント・上限境界・Vision グリッド分割の `pytest` 単体テストを追加 — 状態: **未着手**
##### T979.3.2 [終盤][CI] Dawn CI で Python 計画表駆動の重みロード・Vision 推論出力一致を検証 — 状態: **未着手**
##### T979.3.3 [終盤][テスト] iPhone Safari 模擬上限（`maxBufferSize=683 MiB`）での分割計画回帰を検証 — 状態: **未着手**

### T980 [終盤][Python][ビルド] ビルド前処理・資産マニフェスト・タスクランナー（`vite.config.ts` 170 行内生成部・`Makefile`・`package.json`）の Python 統合オーケストレータ化 — 状態: **未着手**
- 背景: `vite.config.ts` 内に散在するコード生成・モデル／トークナイザ一覧解決と、`Makefile`・`package.json` に分散したビルド／検査コマンドを単一の Python タスクランナー（`scripts/build_all.py`）へ集約し、Vite は純粋な JS/CSS バンドルのみに徹する。

#### T980.1 [終盤][Python] `vite.config.ts` 前処理ロジックの Python 抽出 — 状態: **未着手**
##### T980.1.1 [終盤][Python] `python_archive`・カタログ分割・WGSL バンドル・資産マニフェスト生成を `scripts/build_assets.py` へ統合 — 状態: **未着手**
##### T980.1.2 [終盤][整理] `vite.config.ts` から `./src/models.ts`・`./src/page/folder.ts` 直接参照を排し Python 生成マニフェスト読込へ切替 — 状態: **未着手**
##### T980.1.3 [終盤][整理] `vite.config.ts` のカスタムプラグインを最小限の静的マニフェスト注入のみへ縮退 — 状態: **未着手**

#### T980.2 [終盤][Python][CI] 開発・検証タスクランナーの Python 統一 — 状態: **未着手**
##### T980.2.1 [終盤][Python] `codegen`・`lint`・`types`・`contracts`・`build` を一括／部分実行できる Python CLI（`scripts/dev.py`）を整備 — 状態: **未着手**
##### T980.2.2 [終盤][整理] `Makefile` のターゲットを `scripts/dev.py` 呼び出しへ簡素化 — 状態: **未着手**
##### T980.2.3 [終盤][整理] `package.json` の複合スクリプトを `scripts/dev.py` 呼び出しへ統一 — 状態: **未着手**

#### T980.3 [終盤][テスト] ビルド決定論性・監視リビルド・CI 再現検証 — 状態: **未着手**
##### T980.3.1 [終盤][テスト] `scripts/build_assets.py` の決定論的出力と差分ゼロを `pytest` で検証 — 状態: **未着手**
##### T980.3.2 [終盤][テスト] 開発サーバのファイル監視リビルドと本番 `npm run build` 成果物一致を確認 — 状態: **未着手**
##### T980.3.3 [終盤][CI] `dist-check` と全 CI ワークフローでの通過を確認 — 状態: **未着手**

### T981 [終盤][Python][Worker] ダウンロードジョブ計画・Range 分割・Worker ロード状態機械・計測集計（`jobs.ts` 525 行・`worker/` 残余 8 本約 900 行）の Python 正本化 — 状態: **未着手**
- 背景: `src/runtime/jobs.ts`（525 行）のチャンク分割・再試行・進捗計算、および `src/runtime/worker/` の残余非ホットパス群（`load.ts` 240 行・`ranges.ts` 198 行・`timing.ts` 149 行・`translate.ts` 101 行・`request.ts` 74 行・`loaded.ts` 51 行・`head.ts` 45 行・`outdated.ts` 42 行）はすべてロード／通信制御であり、Python 正本へ集約できる。

#### T981.1 [終盤][Python] `src/runtime/jobs.ts`（525 行）・`worker/ranges.ts`（198 行）のダウンロード計画 Python 化 — 状態: **未着手**
##### T981.1.1 [終盤][Python] `jobs.ts`・`ranges.ts` の Range チャンク分割・並列度決定を `src/python/engine/download_plan.py` へ移行 — 状態: **未着手**
##### T981.1.2 [終盤][Python] リトライバックオフ・進捗率算出ロジックを `download_plan.py` へ集約 — 状態: **未着手**
##### T981.1.3 [終盤][整理] TS 側 `jobs.ts`・`ranges.ts` を `fetch` 実行とストリーム転送のみの薄いランナーへ縮小 — 状態: **未着手**

#### T981.2 [終盤][Python] Worker ロード状態機械・計測・鮮度判定（`load.ts`・`timing.ts`・`translate.ts`・`request.ts`・`loaded.ts`・`head.ts`・`outdated.ts`）の Python 化 — 状態: **未着手**
##### T981.2.1 [終盤][Python] `load.ts`・`loaded.ts`・`request.ts`・`translate.ts` のモデルロード状態機械を Python 正本へ集約 — 状態: **未着手**
##### T981.2.2 [終盤][Python] `head.ts`・`outdated.ts` のキャッシュ鮮度判定を Python 正本へ集約 — 状態: **未着手**
##### T981.2.3 [終盤][Python] `timing.ts` の区間計測集計・サマリ整形を Python 正本へ集約 — 状態: **未着手**

#### T981.3 [終盤][テスト] ダウンロード計画・Worker 状態機械の回帰検証 — 状態: **未着手**
##### T981.3.1 [終盤][テスト] 途中中断・Range 再試行・並列進捗集計の `pytest` 単体テストを追加 — 状態: **未着手**
##### T981.3.2 [終盤][テスト] ロード状態機械遷移・鮮度判定・異常復帰の `pytest` 単体テストを追加 — 状態: **未着手**
##### T981.3.3 [終盤][テスト] `worker-check`・`worker-memory-check` を Python 状態機械正本構成へ整合化 — 状態: **未着手**

### T982 [終盤][Python][WebGPU] WebGPU パイプライン形態選定・バインド構成記述・起動グラフ組立（`gpu/{forms,tokenforms,start,block-cache,extensions}.ts` 計 1,117 行）の Python 計画正本化 — 状態: **未着手**
- 背景: `src/runtime/gpu/` のうち `forms.ts`（335 行）・`tokenforms.ts`（340 行）・`extensions.ts`（168 行）・`start.ts`（147 行）・`block-cache.ts`（127 行）はモデル起動時にパイプライン種別とバインド構成を決める非ホットパス処理であり、Python で決定論的な実行計画 JSON を生成する形へ寄せられる。

#### T982.1 [終盤][Python] `gpu/forms.ts`・`tokenforms.ts`・`extensions.ts` のパイプライン選定 Python 化 — 状態: **未着手**
##### T982.1.1 [終盤][Python] 層種別・量子化形式に応じた標準 WebGPU パイプライン形態・ワークグループ寸法選定を Python 計画器へ移行 — 状態: **未着手**
##### T982.1.2 [終盤][Python] 拡張機能（MoE・MXFP4・Sparse・ViT）のパイプライン選定記述を Python 計画器へ移行 — 状態: **未着手**
##### T982.1.3 [終盤][整理] TS 側 `forms.ts`・`tokenforms.ts`・`extensions.ts` を Python 記述表からの `createComputePipelineAsync` 発行のみへ縮退 — 状態: **未着手**

#### T982.2 [終盤][Python] `gpu/start.ts`・`block-cache.ts` の起動計画とキャッシュ鍵管理の Python 化 — 状態: **未着手**
##### T982.2.1 [終盤][Python] `gpu/start.ts` の初期化順序・依存グラフ組立を Python 正本へ集約 — 状態: **未着手**
##### T982.2.2 [終盤][Python] `gpu/block-cache.ts` のブロックキャッシュ鍵設計・無効化ルールを Python 正本へ集約 — 状態: **未着手**
##### T982.2.3 [終盤][整理] TS 側の重複起動判定ロジックを削除し薄い初期化ランナーへ縮退 — 状態: **未着手**

#### T982.3 [終盤][テスト][CI] 全モデル家族パイプライン選定一致と Dawn 検証 — 状態: **未着手**
##### T982.3.1 [終盤][テスト] 全 25 モデル家族×量子化形式でのパイプライン選定一致を `pytest` で検証 — 状態: **未着手**
##### T982.3.2 [終盤][テスト] ブロックキャッシュ鍵の衝突ゼロ・パラメータ変更時失効を `pytest` で検証 — 状態: **未着手**
##### T982.3.3 [終盤][CI] Dawn CI・`tests/gpu/` でパイプライン選定結果と推論出力の一致を確認 — 状態: **未着手**

### T983 [終盤][Python][ランタイム] `src/runtime/forward/` 残余セットアップ・KV/ステージング計画・型定義（`forward/{alone,cache,gpusidehelpers,engine-types,staging,control}.ts` 計 877 行）の Python 正本化 — 状態: **未着手**
- 背景: `T968.2`・`T968.3` の外側に残る `forward/` のロード時セットアップ（`alone.ts` 389 行・`cache.ts` 169 行・`gpusidehelpers.ts` 115 行・`engine-types.ts` 102 行・`staging.ts` 61 行・`control.ts` 41 行）のうち、オフセット計算・制御ビットレイアウト・型定義を Python 正本＋自動生成へ統一する。

#### T983.1 [終盤][Python] KV/ステージング配置計算と制御ビット定義の Python 化 — 状態: **未着手**
##### T983.1.1 [終盤][Python] `cache.ts`・`staging.ts` の KV / ステージングバッファオフセット計算を `src/python/engine/plan.py` へ統合 — 状態: **未着手**
##### T983.1.2 [終盤][Python] `control.ts` の制御ビットレイアウト・フラグ定義を Python 正本へ統合 — 状態: **未着手**
##### T983.1.3 [終盤][Python] `engine-types.ts` を `scripts/gen_schema.py` による Python 正本からの自動生成へ移行 — 状態: **未着手**

#### T983.2 [終盤][Python] `alone.ts`・`gpusidehelpers.ts` のロード時計画分離 — 状態: **未着手**
##### T983.2.1 [終盤][Python] `alone.ts` の GPU 単独配置初期化パラメータ計算を Python 計画器へ移行 — 状態: **未着手**
##### T983.2.2 [終盤][Python] `gpusidehelpers.ts` のハイブリッド補助配置計算を Python 計画器へ移行 — 状態: **未着手**
##### T983.2.3 [終盤][整理] TS 側 `alone.ts`・`gpusidehelpers.ts` を実行ループ呼び出しのみへ簡素化 — 状態: **未着手**

#### T983.3 [終盤][テスト] 生成型定義・オフセット整合・推論一致検証 — 状態: **未着手**
##### T983.3.1 [終盤][テスト] `scripts/gen_schema.py --check` による `engine-types.ts` ドリフトゼロ検証を追加 — 状態: **未着手**
##### T983.3.2 [終盤][テスト] KV・ステージングオフセットと制御ビット配置の整合を `pytest` で検証 — 状態: **未着手**
##### T983.3.3 [終盤][テスト] `tests/gpu-part/`・`tests/runtime/` で初期化計画と推論結果の一致を確認 — 状態: **未着手**

### T984 [終盤][Python][WASM] `kernels/` メタ定義生成（`blocks/types.ts` 378 行の Python 自動生成化）と `wasm64` 変換の `kernels/build.py` 集約検証 — 状態: **未着手**
- 背景: WASM SIMD 計算本体（AssemblyScript）はホットパスとして残すが、`kernels/blocks/types.ts`（378 行）のブロック定数・型定義や `kernels/wasm64.ts` の後段パッチ処理はビルド時生成であり、Python（`scripts/gen_schema.py`・`kernels/build.py`）へ集約可能か検証・統合する。

#### T984.1 [終盤][Python] `kernels/blocks/types.ts` の `schema/packings.json` Python 自動生成化 — 状態: **未着手**
##### T984.1.1 [終盤][Python] `scripts/gen_schema.py` を拡張しスーパーブロック／IQ の定数・オフセット定義を `schema/packings.json` から自動生成 — 状態: **未着手**
##### T984.1.2 [終盤][整理] 手書き `kernels/blocks/types.ts` を自動生成出力へ切替 — 状態: **未着手**
##### T984.1.3 [終盤][CI] `gen_schema.py --check` に `kernels/blocks/types.ts` ドリフト防止検査を追加 — 状態: **未着手**

#### T984.2 [終盤][Python] `kernels/wasm64.ts` 後段パッチの `kernels/build.py` 集約可否検証 — 状態: **未着手**
##### T984.2.1 [終盤][評価] `afterCompile` の 64-bit メモリ宣言書換を `kernels/build.py` 内の純 Python WASM セクション書換へ寄せられるか検証 — 状態: **未着手**
##### T984.2.2 [終盤][Python] 可能な 64-bit メモリ宣言書換を `kernels/build.py` へ統合 — 状態: **未着手**
##### T984.2.3 [終盤][整理] `kernels/wasm64.ts` から移行済み処理を削除し AST パッチ最小部のみへ縮退 — 状態: **未着手**

#### T984.3 [終盤][テスト] バイナリ一致と `wasm64` 回帰確認 — 状態: **未着手**
##### T984.3.1 [終盤][テスト] 自動生成前後でコンパイル済み `.wasm` のバイナリ一致を確認 — 状態: **未着手**
##### T984.3.2 [終盤][テスト] 全カーネル単体テスト（Q8_0・Q4_K・3 値・IQ・MXFP4）の通過を確認 — 状態: **未着手**
##### T984.3.3 [終盤][テスト] `wasm64` 回帰テスト（`T947`）で変換前後バイナリと実行結果の一致を確認 — 状態: **未着手**

### T985 [終盤][Python][UI] `src/page/` 末尾非 DOM 設定・モデル解決・入力整形ヘルパ（8 本計 600 行）の Python 正本化 — 状態: **未着手**
- 背景: `T971.2.1`・`T978` の外側に残る `settings.ts`（136 行）・`model.ts`（113 行）・`composer.ts`（91 行）・`folder.ts`（75 行）・`answer.ts`（60 行）・`target.ts`（55 行）・`choosing.ts`（43 行）・`shiki-langs.ts`（27 行）の非 DOM ルール（設定既定値・モデル解決・プロンプト整形・言語エイリアス表）を Python 正本へ集約する。

#### T985.1 [終盤][Python] 設定既定値・モデル解決・プロンプト整形ルールの Python 集約 — 状態: **未着手**
##### T985.1.1 [終盤][Python] `settings.ts`・`model.ts`・`target.ts`・`choosing.ts`・`folder.ts` の解決・検証ルールを `src/python/ui/config.py` へ移行 — 状態: **未着手**
##### T985.1.2 [終盤][Python] `composer.ts`・`answer.ts` のプロンプト整形・応答整形ルールを Python 正本へ移行 — 状態: **未着手**
##### T985.1.3 [終盤][Python] `shiki-langs.ts` の言語エイリアス定義を Python 正本へ移行 — 状態: **未着手**

#### T985.2 [終盤][整理] 対象 8 ファイルの極薄 DOM 接着化 — 状態: **未着手**
##### T985.2.1 [終盤][整理] `settings.ts`・`model.ts`・`target.ts`・`choosing.ts`・`folder.ts` を DOM/URL 値受け渡しのみへ縮小 — 状態: **未着手**
##### T985.2.2 [終盤][整理] `composer.ts`・`answer.ts`・`shiki-langs.ts` から重複ビジネスルールを撤去 — 状態: **未着手**
##### T985.2.3 [終盤][整理] 不要となった中間型・ヘルパエクスポートを整理 — 状態: **未着手**

#### T985.3 [終盤][テスト] Python 境界テストと UI 回帰確認 — 状態: **未着手**
##### T985.3.1 [終盤][テスト] `pytest` で設定既定値・モデル解決・プロンプト整形の境界テストを追加 — 状態: **未着手**
##### T985.3.2 [終盤][テスト] 言語エイリアス解決とコードハイライト指定の単体テストを追加 — 状態: **未着手**
##### T985.3.3 [終盤][テスト] ブラウザ E2E で設定復元・モデル切替・送信整形の回帰ゼロを確認 — 状態: **未着手**

### T986 [終盤][Python][依存整理] Python 正本化に伴う不要 npm 依存撤去（`@huggingface/jinja`・`fflate`・`valibot`・旧 TS テスト依存）とバンドル軽量化 — 状態: **未着手**
- 背景: `fflate`（`native-core.ts` 8 箇所）・`@huggingface/jinja`（`jinja.ts` 4 箇所）・`valibot`（3 箇所）は旧 TS 重複経路やスキーマ検証のためだけに導入されており、Python 標準ライブラリ（`zipfile`）および Python 正本（`template.py`・契約検証）への一本化完了後に丸ごと撤去できる。

#### T986.1 [終盤][Python] ランタイム npm 依存（`@huggingface/jinja`・`fflate`・`valibot`）の撤去 — 状態: **未着手**
##### T986.1.1 [終盤][整理] `T966`・`T968`・`T970` 完了後に `@huggingface/jinja` を `package.json` から削除し `template.py` へ完全切替 — 状態: **未着手**
##### T986.1.2 [終盤][整理] `fflate` を `package.json` から削除し Python 標準 `zipfile` へ完全切替 — 状態: **未着手**
##### T986.1.3 [終盤][整理] `valibot` を `package.json` から削除し Python スキーマ検証へ完全切替 — 状態: **未着手**

#### T986.2 [終盤][整理] 開発用 npm 依存（`@babel/parser`・`amaro`・`selenium-webdriver`・`vitest` 等）の棚卸しと削減 — 状態: **未着手**
##### T986.2.1 [終盤][整理] `T974`〜`T977` 完了後に不要となった `@babel/parser`・`amaro`・`selenium-webdriver`・`vitest` を `devDependencies` から削除 — 状態: **未着手**
##### T986.2.2 [終盤][整理] `package-lock.json` を再生成し孤立パッケージ・`npm audit` 警告を解消 — 状態: **未着手**
##### T986.2.3 [終盤][整理] 依存削除に伴う未使用設定・インポート残骸を全リポジトリから除去 — 状態: **未着手**

#### T986.3 [終盤][計測][テスト] バンドル削減計測と全ビルド・CI 通過確認 — 状態: **未着手**
##### T986.3.1 [終盤][計測] 撤去前後の `dist/` バンドルサイズ・`node_modules` 容量・初回ロード時間を計測記録 — 状態: **未着手**
##### T986.3.2 [終盤][テスト] クリーン環境での `npm ci`・`npm run build`・`dist-check` 通過を確認 — 状態: **未着手**
##### T986.3.3 [終盤][CI] 全 `pytest` と GitHub Actions ワークフローのグリーン通過を確認 — 状態: **未着手**

### T987 [終盤][Python][CI] `.github/workflows/` 14 本（2,029 行）内のインライン Bash / Node スクリプトの Python CI ヘルパ（`scripts/ci/`）抽出・統一 — 状態: **未着手**
- 背景: 14 本の GitHub Actions ワークフロー（`browsers.yml` 405 行・`gpu-prompt.yml` 304 行・`tests.yml` 167 行・`models.yml` 154 行等、計 2,029 行）に 61 箇所の `node`/`npx` 呼び出しと多数のインラインシェルが散在している。これをテスト可能な Python CI ヘルパへ抽出する。

#### T987.1 [終盤][Python] ワークフロー内インラインロジックの `scripts/ci/` 抽出 — 状態: **未着手**
##### T987.1.1 [終盤][Python] プレビュー配信・ヘルスチェック待機・ログ採取を `scripts/ci/` Python モジュールへ抽出 — 状態: **未着手**
##### T987.1.2 [終盤][Python] アーティファクト比較・`GITHUB_STEP_SUMMARY` サマリ整形を `scripts/ci/` へ抽出 — 状態: **未着手**
##### T987.1.3 [終盤][Python] 環境準備・対象マトリクス選定・キャッシュ鍵判定ロジックを `scripts/ci/` へ統一 — 状態: **未着手**

#### T987.2 [終盤][CI] 全 14 ワークフローの宣言的スリム化 — 状態: **未着手**
##### T987.2.1 [終盤][CI] 大規模ワークフロー（`browsers.yml`・`gpu-prompt.yml`・`tests.yml`・`models.yml`）を `python3 scripts/ci/...` 呼び出しへ切替 — 状態: **未着手**
##### T987.2.2 [終盤][CI] 残り 10 ワークフローのインライン Bash / Node 片を `scripts/ci/` 呼び出しへ統一 — 状態: **未着手**
##### T987.2.3 [終盤][整理] ワークフロー YAML 間の重複ステップ定義を整理し行数を削減 — 状態: **未着手**

#### T987.3 [終盤][テスト] CI ヘルパのローカル単体テストと全ワークフロー回帰検証 — 状態: **未着手**
##### T987.3.1 [終盤][テスト] `scripts/ci/` の主要分岐（失敗判定・サマリ整形・対象選定）を `pytest` でローカル検証可能にする — 状態: **未着手**
##### T987.3.2 [終盤][テスト] `workflows-check` で全 14 ワークフローの構文・呼び出し先実在を検証 — 状態: **未着手**
##### T987.3.3 [終盤][CI] PR・手動起動で全ワークフローの実行回帰ゼロを確認 — 状態: **未着手**

### T988 [終盤][Python][ランタイム] `forward/engine.ts`（573 行）・`gpuside.ts`（554 行）のロード時スクラッチ配置・重み表構築を Python 計画へ分離しホットループのみへ純化 — 状態: **未着手**
- 背景: `src/runtime/forward/engine.ts`（573 行）および `gpuside.ts`（554 行）は単一の巨大な生成関数内に「ロード時 1 回限りのスクラッチバッファ割当・層別重みオフセット表構築」と「1 トークン毎のホットループ」が混在している。非ホットパス部分を Python 計画器へ切り出す。

#### T988.1 [終盤][Python] スクラッチ配置・層別オフセット表の Python 計画器抽出 — 状態: **未着手**
##### T988.1.1 [終盤][Python] `createForward` 内のロード時スクラッチバッファオフセット計算を `src/python/engine/plan.py` へ移行 — 状態: **未着手**
##### T988.1.2 [終盤][Python] 層別重みオフセット表構築ロジックを `src/python/engine/plan.py` へ移行 — 状態: **未着手**
##### T988.1.3 [終盤][Python] `gpuside.ts` のロード時ハイブリッド配置テーブル計算を Python 計画器へ移行 — 状態: **未着手**

#### T988.2 [終盤][整理] `engine.ts`・`gpuside.ts` のホットループ純化 — 状態: **未着手**
##### T988.2.1 [終盤][整理] `engine.ts` を Python が渡すフラットなオフセット表を読むだけの純粋な 1 トークン実行ループへ縮退 — 状態: **未着手**
##### T988.2.2 [終盤][整理] `gpuside.ts` からロード時計算分岐を撤去しハイブリッド実行ループのみへ縮退 — 状態: **未着手**
##### T988.2.3 [終盤][テスト] 計画 JSON のスキーマ検証とオフセット重複・境界超過チェックを `pytest` に追加 — 状態: **未着手**

#### T988.3 [終盤][ベンチマーク][テスト] 推論速度非劣化と数値一致の検証 — 状態: **未着手**
##### T988.3.1 [終盤][テスト] 全モデル家族（Llama・Qwen3.5・Gemma 3/4・MoE・3 値・MXFP4）で分離前後のビット／許容誤差一致を確認 — 状態: **未着手**
##### T988.3.2 [終盤][ベンチマーク] CPU・WebGPU の decode tok/s および prefill ms/tok に劣化がないことを計測確認 — 状態: **未着手**
##### T988.3.3 [終盤][テスト] `tests/runtime/`・`tests/gpu/` 全契約テスト通過を確認 — 状態: **未着手**

### T989 [終盤][Python][ランタイム] `gpu/block.ts` 初期化計画・`forward/threads.ts` スレッド分割計画の Python 分離と TS 設定ファイル整理 — 状態: **未着手**
- 背景: `gpu/block.ts`（538 行）のロード時ブロック容量計算（`prepare`・`roomFor`）と `forward/threads.ts`（374 行）のスレッド数／行分割計画・理由文言は非ホットパスであり Python 計画器へ切り出せる。また全 Python 化完了後に不要となる TS テスト設定（`tsconfig.tests.json`・`vitest.config.ts`・`bunfig.toml`）を最終整理する。

#### T989.1 [終盤][Python] `gpu/block.ts`・`forward/threads.ts` の計画ロジック Python 分離 — 状態: **未着手**
##### T989.1.1 [終盤][Python] `gpu/block.ts` のブロック容量算出（`roomFor`）とバインド記述生成を Python 計画器へ移行 — 状態: **未着手**
##### T989.1.2 [終盤][Python] `forward/threads.ts` のスレッド数・行チャンク分割計画・`shortWords` 文言を Python 計画器へ移行 — 状態: **未着手**
##### T989.1.3 [終盤][整理] TS 側 `block.ts`・`threads.ts` をコマンド発行と `Atomics` 同期実行のみへ純化 — 状態: **未着手**

#### T989.2 [終盤][整理] Python 化完了後の TS 設定ファイル最小化 — 状態: **未着手**
##### T989.2.1 [終盤][整理] `T974`〜`T986` 完了後に不要となった `tsconfig.tests.json`・`vitest.config.ts`・`bunfig.toml` を撤去 — 状態: **未着手**
##### T989.2.2 [終盤][整理] 残存 TS（ホットパス＋最小ブラウザ接着）用の最小 `tsconfig.json` へ集約 — 状態: **未着手**
##### T989.2.3 [終盤][整理] `biome.json` の対象パスと除外ルールを最小 TS 構成へ整合化 — 状態: **未着手**

#### T989.3 [終盤][テスト] 計画一致と最小構成ビルド・型検査確認 — 状態: **未着手**
##### T989.3.1 [終盤][テスト] `roomFor`・スレッド分割計画の境界条件を `pytest` で検証 — 状態: **未着手**
##### T989.3.2 [終盤][CI] `tests/runtime/`・Dawn CI でブロック実行・マルチスレッド同期の一致を確認 — 状態: **未着手**
##### T989.3.3 [終盤][テスト] `npm run types`・`npm run lint`・`npm run build`・全 `pytest` の通過を確認 — 状態: **未着手**

### T990 [終盤][Python][推論] サンプリング処理（`kernels/kernel/sample.ts` 337 行の重複除去）の `engine/sampler.py` 単一正本化 — 状態: **未着手**
- 背景: `kernels/kernel/sample.ts`（337 行）は `argmax` 以外に `penalize`・`DRY`・`temperature`・`top-k`・`min-p`・`top-p` を AssemblyScript で再実装しており `src/python/engine/sampler.py` と二重管理になっている。サンプリングは 1 トークンあたり 1 回しか走らないため、`argmax`（および大語彙 Top-K 事前抽出）のみ WASM/WGSL に残し、本体を `engine/sampler.py` 単一正本へ統合する。

#### T990.1 [終盤][Python] `engine/sampler.py` への全バックエンド共通サンプリング統合 — 状態: **未着手**
##### T990.1.1 [終盤][Python] CPU・WebGPU 共通でロジット（または Top-K 候補）を `engine/sampler.py` へ渡す統一インターフェースを実装 — 状態: **未着手**
##### T990.1.2 [終盤][Python] `DRY`・`presence`・`frequency`・`logit_bias`・文法制約（`T916`）・Mirostat（`T959`）の全バックエンド一元実行を結線 — 状態: **未着手**
##### T990.1.3 [終盤][Python] 温度 0（greedy）時の高速 `argmax` ショートカット契約を統一 — 状態: **未着手**

#### T990.2 [終盤][整理] `kernels/kernel/sample.ts` 重複撤去とバイナリ軽量化 — 状態: **未着手**
##### T990.2.1 [終盤][整理] `kernels/kernel/sample.ts` から重複サンプリング関数（`DRY`・`top-p`・`min-p`・ペナルティ群）を撤去 — 状態: **未着手**
##### T990.2.2 [終盤][整理] WASM 側に高速 `argmax` と大語彙 Top-K 事前抽出のみを残しエクスポート表を更新 — 状態: **未着手**
##### T990.2.3 [終盤][計測] 撤去前後の `.wasm` バイナリサイズ削減量を計測記録 — 状態: **未着手**

#### T990.3 [終盤][ベンチマーク][テスト] オーバーヘッド計測と決定論的一致検証 — 状態: **未着手**
##### T990.3.1 [終盤][ベンチマーク] 語彙 32k / 128k / 256k での Python サンプラ呼出オーバーヘッド（ms/tok）を計測し 1% 未満を確認 — 状態: **未着手**
##### T990.3.2 [終盤][テスト] 固定シードでの CPU・WebGPU・Python 単体の出力トークン完全一致を `pytest` で検証 — 状態: **未着手**
##### T990.3.3 [終盤][テスト] `tests/kernels/`・`tests/bench/sample-bench.ts` 関連回帰の全通過を確認 — 状態: **未着手**

### T991 [終盤][Python][評価] `forward/{engineloop,attention,ffn,linear,convolution}.ts`（1,048 行）の Python 層駆動（`modelforward.py`）移行可否ベンチと段階統合 — 状態: **未着手**
- 背景: `src/python/engine/modelforward.py`（307 行）＋`engine/kernels.py`（`ctypes.CDLL`）が既に Python 側順伝播を持つ一方、`src/runtime/forward/{engineloop,attention,ffn,linear,convolution}.ts`（1,048 行）に層ディスパッチが重複している。1 層・1 トークン単位の Python 外側ループ駆動で速度劣化が許容範囲（数%以内）に収まるかを実測し、可能な範囲を Python 正本へ統合する。

#### T991.1 [終盤][評価] Python 外側ループ駆動（`ctypes.CDLL` / WebGPU バッチ送信）のオーバーヘッド実測 — 状態: **未着手**
##### T991.1.1 [終盤][ベンチマーク] 1 層ごとの Python→WASM（`ctypes.CDLL`）呼出コストと現行 TS `engineloop.ts` の tok/s 差を PC・iPhone・Android で計測 — 状態: **未着手**
##### T991.1.2 [終盤][ベンチマーク] 1 層／バッチ単位の Python→WebGPU 駆動オーバーヘッドを実測比較 — 状態: **未着手**
##### T991.1.3 [終盤][設計] 実測に基づき「Python 駆動へ統合する層制御」と「TS ホットループに据え置く層制御」の最終境界を確定 — 状態: **未着手**

#### T991.2 [終盤][Python] 許容範囲内の層ディスパッチ統合と重複 TS 削減 — 状態: **未着手**
##### T991.2.1 [終盤][Python] 速度劣化が許容範囲の非マルチスレッド／状態層／拡張層ディスパッチを `modelforward.py` 正本へ統合 — 状態: **未着手**
##### T991.2.2 [終盤][整理] 統合済み重複層制御を `forward/{engineloop,attention,ffn,linear,convolution}.ts` から削減 — 状態: **未着手**
##### T991.2.3 [終盤][ドキュメント] 最終境界と実測根拠を `docs/architecture.md` へ記録 — 状態: **未着手**

#### T991.3 [終盤][テスト] 統合後の全家族数値一致と速度回帰確認 — 状態: **未着手**
##### T991.3.1 [終盤][テスト] 統合後の全モデル家族で Python 駆動対 TS 駆動の出力ロジット一致を `pytest` で検証 — 状態: **未着手**
##### T991.3.2 [終盤][ベンチマーク] `/benchmark/` 実測で許容閾値内の速度維持を確認 — 状態: **未着手**
##### T991.3.3 [終盤][テスト] マルチスレッド・キャンセル・状態リセットの境界回帰テスト通過を確認 — 状態: **未着手**

### T992 [終盤][Python][WebGPU] WebGPU 層別コマンド発行ロジック（`gpu/` 8 本計 1,609 行）の Python ディスパッチテープ生成＋極薄 TS リプレイ層化 — 状態: **未着手**
- 背景: `src/runtime/gpu/{tokens,tokenrun,attention,tokenattention,linear,moe,convolution,mxfp4}.ts`（計 1,609 行）は層種別・量子化種別ごとの条件分岐と `dispatchWorkgroups` 組立を TS で手書きしている。モデルロード時に Python（`src/python/gpu/dispatch_plan.py`）がフラットなディスパッチ命令列（パイプライン ID・バインド群 ID・`gx/gy/gz`）を生成し、TS 側は数十行のテープ再生ループのみとすることで、速度劣化ゼロで WebGPU 層制御を Python 正本化できる。

#### T992.1 [終盤][Python] Python ディスパッチテープ生成器（`src/python/gpu/dispatch_plan.py`）の実装 — 状態: **未着手**
##### T992.1.1 [終盤][Python] Decode（1 トークン）・Prefill（ブロック）の層別ディスパッチ命令列生成を `src/python/gpu/dispatch_plan.py` に実装 — 状態: **未着手**
##### T992.1.2 [終盤][Python] Attention・MoE・Convolution・MXFP4 拡張層と uniform 更新オフセットのテープ生成を実装 — 状態: **未着手**
##### T992.1.3 [終盤][Python] ディスパッチテープのバイナリ／フラット配列シリアライズ形式を定義 — 状態: **未着手**

#### T992.2 [終盤][WebGPU][整理] 極薄 TS リプレイ層実装と既存 8 ファイルの縮退 — 状態: **未着手**
##### T992.2.1 [終盤][WebGPU] 生成されたフラット命令列を `GPUComputePassEncoder` へ流し込む極薄 TS リプレイ層（約 80 行）を実装 — 状態: **未着手**
##### T992.2.2 [終盤][整理] `gpu/{tokens,tokenrun,attention,tokenattention}.ts` の分岐・組立コードを撤去しリプレイ層へ統合 — 状態: **未着手**
##### T992.2.3 [終盤][整理] `gpu/{linear,moe,convolution,mxfp4}.ts` の分岐・組立コードを撤去しリプレイ層へ統合 — 状態: **未着手**

#### T992.3 [終盤][テスト][性能] テープ生成単体テスト・Dawn 一致・実機速度非劣化検証 — 状態: **未着手**
##### T992.3.1 [終盤][テスト] 全モデル家族×量子化形式のディスパッチテープ整合を `pytest` で検証 — 状態: **未着手**
##### T992.3.2 [終盤][CI] Dawn CI で全モデル家族の出力ロジット完全一致を検証 — 状態: **未着手**
##### T992.3.3 [終盤][ベンチマーク] iPhone Safari・Android 実機で decode / prefill 速度非劣化を確認 — 状態: **未着手**

### T993 [終盤][Python][Worker] `src/runtime/worker.ts`（288 行）のメッセージルータ・`loadOf`/`generate` 制御の Python RPC コントローラ集約 — 状態: **未着手**
- 背景: `src/runtime/worker.ts`（288 行）は `loadOf`（122 行）・`generate`（53 行）・`translationSaid`・`receive` の Worker 側ビジネスフローを TS で保持している。Pyodide 起動後は Python 側 RPC コントローラ（`src/python/engine/worker_rpc.py`）へ全コマンドを委譲し、`worker.ts` を約 40 行の `onmessage`/`postMessage` 橋渡しのみへ縮退する。

#### T993.1 [終盤][Python] Python Worker RPC コントローラ（`src/python/engine/worker_rpc.py`）の実装 — 状態: **未着手**
##### T993.1.1 [終盤][Python] `init`・`load`・`generate`・`translate`・`cancel` の状態遷移を `src/python/engine/worker_rpc.py` へ集約 — 状態: **未着手**
##### T993.1.2 [終盤][Python] 進捗イベント・エラー通知・キャンセル競合制御を Python RPC 層へ統一 — 状態: **未着手**
##### T993.1.3 [終盤][Python] 同時リクエスト排他と構造化エラーレスポンス整形を実装 — 状態: **未着手**

#### T993.2 [終盤][整理] `src/runtime/worker.ts` の極薄グルー化 — 状態: **未着手**
##### T993.2.1 [終盤][整理] `worker.ts` の `loadOf`・`generate`・`translationSaid` 本体を撤去し Python RPC 呼び出しへ切替 — 状態: **未着手**
##### T993.2.2 [終盤][整理] `src/runtime/worker.ts` を約 40 行の `onmessage` → Python 委譲と `postMessage` 転送のみへ縮退 — 状態: **未着手**
##### T993.2.3 [終盤][整理] 転送バッファ（Transferable）所有権移動の境界契約を整理 — 状態: **未着手**

#### T993.3 [終盤][テスト] Worker RPC 契約と中断・エラー復帰の検証 — 状態: **未着手**
##### T993.3.1 [終盤][テスト] `pytest` で全メッセージ種別・途中中断・例外通知の単体テストを網羅 — 状態: **未着手**
##### T993.3.2 [終盤][テスト] 連続モデル切替・同時リクエスト拒否の境界テストを追加 — 状態: **未着手**
##### T993.3.3 [終盤][テスト] ブラウザ E2E でチャット生成・翻訳・モデル切替・キャンセルの回帰ゼロを確認 — 状態: **未着手**

### T994 [終盤][Python][配信] `scripts/python_archive.py` の機能別アーカイブ遅延分割（`core` / `converter` / `gpu` / `benchmark` / `ui`）と Pyodide オンデマンド展開 — 状態: **未着手**
- 背景: 現行 `scripts/python_archive.py` は `engine.zip`・`converter.zip` の 2 分割のみであり、`T966`〜`T993` で Python モジュール群（`gpu/`・`benchmark/`・`ui/`・WGSL 生成器等）が増えると全訪問時に読み込む `engine.zip` が肥大化する。機能別に再現可能 ZIP を分割し、必要時のみ Pyodide へ遅延展開する基盤を整備する。

#### T994.1 [終盤][Python] 機能別再現可能アーカイブ分割とサイズ予算管理 — 状態: **未着手**
##### T994.1.1 [終盤][Python] `scripts/python_archive.py` を拡張し `core`・`converter`・`gpu`・`benchmark`・`ui` の決定論的 ZIP 分割生成を実装 — 状態: **未着手**
##### T994.1.2 [終盤][Python] 各アーカイブのファイルサイズ上限予算チェックと差分レポートを追加 — 状態: **未着手**
##### T994.1.3 [終盤][Python] アーカイブ別マニフェスト（ハッシュ・収録モジュール一覧）を生成 — 状態: **未着手**

#### T994.2 [終盤][Worker] Pyodide オンデマンド遅延展開ローダ実装 — 状態: **未着手**
##### T994.2.1 [終盤][Worker] `worker/pyodide.ts` に必要機能の初回利用時のみ対応 ZIP を取得・`unpackArchive` する遅延ローダを実装 — 状態: **未着手**
##### T994.2.2 [終盤][Worker] 展開済みアーカイブ管理と重複 fetch 防止（in-flight Promise 共有）を実装 — 状態: **未着手**
##### T994.2.3 [終盤][Worker] 遅延アーカイブ取得失敗時のリトライおよび安全エラー通知を実装 — 状態: **未着手**

#### T994.3 [終盤][テスト][ベンチマーク] アーカイブ網羅・重複禁止・起動時間回帰検証 — 状態: **未着手**
##### T994.3.1 [終盤][テスト] `src/python/` の全 `.py` がちょうど 1 つのアーカイブに収まり漏れ・重複がないことを検証する `pytest` 契約を追加 — 状態: **未着手**
##### T994.3.2 [終盤][テスト] 遅延アーカイブ未取得→初回アクセス展開→2 回目キャッシュ再利用の E2E テストを追加 — 状態: **未着手**
##### T994.3.3 [終盤][ベンチマーク] チャット初回起動時の Python 展開サイズと起動時間（ms）が分割前より短縮されることを実測確認 — 状態: **未着手**

### T995 [終盤][Python][信頼性] Pyodide JS↔Python FFI 境界のゼロコピー転送・`PyProxy` リーク自動検知とライフサイクル統一 — 状態: **未着手**
- 背景: `T966`〜`T993` で Python 化が進むほど JS↔Python 間の FFI 往復が増える。`PyProxy.destroy()` 漏れや不要な配列コピーは iPhone Safari 等の低 RAM 環境でメモリリーク・Jetsam OOM の原因になるため、安全な FFI ラッパと自動リーク検査を整備する。

#### T995.1 [終盤][Python] ゼロコピー `memoryview` / `TypedArray` 橋渡しと `PyProxy` 自動解放ラッパ — 状態: **未着手**
##### T995.1.1 [終盤][ランタイム] `toJs({ create_proxies: false })`・`create_pyproxies` 抑制・`try/finally` 自動 `destroy()` を強制する共通 FFI ヘルパを整備 — 状態: **未着手**
##### T995.1.2 [終盤][Python] 大容量テンソル・ロジット・ディスパッチテープの受け渡しをコピー無し `memoryview` / `Uint32Array` ビューへ統一 — 状態: **未着手**
##### T995.1.3 [終盤][ランタイム] 既存の生 `pyodide.globals.get()` / 直接 `PyProxy` 保持箇所を共通 FFI ヘルパ経由へ移行 — 状態: **未着手**

#### T995.2 [終盤][テスト] `PyProxy` リーク・ゼロコピー検証スイート整備 — 状態: **未着手**
##### T995.2.1 [終盤][テスト] ゼロコピー転送のバッファ非複製と例外発生時の確実な `destroy()` を単体テストで検証 — 状態: **未着手**
##### T995.2.2 [終盤][テスト] 長時間生成・モデル切替・ベンチマーク反復後に未解放 `PyProxy` 数が 0 であることを検証する回帰テストを追加 — 状態: **未着手**
##### T995.2.3 [終盤][テスト] `PyProxy` リークを意図的に発生させた際にテストが確実に失敗する負例検証を追加 — 状態: **未着手**

#### T995.3 [終盤][実機][CI] 低 RAM ヒープ安定性確認と CI ゲート編入 — 状態: **未着手**
##### T995.3.1 [終盤][実機] iPhone Safari 模擬メモリ負荷下で FFI 経由ヒープ増加が定数範囲内に収まることを確認 — 状態: **未着手**
##### T995.3.2 [終盤][CI] FFI 境界の `PyProxy` リーク・メモリ増加回帰を `tests.yml` へ常時編入 — 状態: **未着手**
##### T995.3.3 [終盤][ドキュメント] FFI ゼロコピー規約と `PyProxy` 禁止パターンを `AGENTS.md` / `docs/architecture.md` へ追記 — 状態: **未着手**

### T996 [終盤][Python][起動] `src/python/` 遅延 import 最適化・循環依存禁止ゲート・`python_facts.py` 生成物最小化（Pyodide コールドスタート予算化） — 状態: **未着手**
- 背景: `T966`〜`T995` で `src/python/` モジュール数が増大する際、初回 `import llm` で重いサブモジュールや不要な NumPy 依存を即時読み込みするとモバイルの Pyodide コールドスタートが悪化する。遅延 import 設計・循環参照検査・`scripts/python_facts.py` 生成物の最小化を仕組み化する。

#### T996.1 [終盤][Python] 遅延 import 最適化と依存グラフ整理 — 状態: **未着手**
##### T996.1.1 [終盤][Python] `src/python/` 全体の import グラフを解析し起動時不要モジュールを一覧化 — 状態: **未着手**
##### T996.1.2 [終盤][Python] `core` 初期化時に変換・ベンチ・GPU 計画・マルチモーダル系が即時ロードされないよう遅延 import 化 — 状態: **未着手**
##### T996.1.3 [終盤][Python] 不要なトップレベル `import numpy` を機能呼び出し時点へ遅延 — 状態: **未着手**

#### T996.2 [終盤][整理] `scripts/python_facts.py`（`src/runtime/built/facts/`）の最小化 — 状態: **未着手**
##### T996.2.1 [終盤][整理] `T968`〜`T970` 完了後に不要となった `src/runtime/built/facts/` 事前生成 TS モジュールを棚卸し — 状態: **未着手**
##### T996.2.2 [終盤][整理] `scripts/python_facts.py` の出力を Pyodide 起動前ブートストラップに必要な最小集合のみへ縮退 — 状態: **未着手**
##### T996.2.3 [終盤][整理] 削除した事前生成モジュール参照箇所を Python 側直接参照へ整理 — 状態: **未着手**

#### T996.3 [終盤][テスト][CI] 循環 import 禁止・起動時間予算ゲート導入 — 状態: **未着手**
##### T996.3.1 [終盤][テスト] 循環 import 禁止を静的検証する `pytest` ゲートを追加 — 状態: **未着手**
##### T996.3.2 [終盤][テスト] 初回 `import llm` 所要時間上限（`python3 -X importtime` 計測）を検証する回帰テストを追加 — 状態: **未着手**
##### T996.3.3 [終盤][CI] 最小化後の `make python`・`npm run build`・ブラウザ初回起動の回帰ゼロと CI 通過を確認 — 状態: **未着手**

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
