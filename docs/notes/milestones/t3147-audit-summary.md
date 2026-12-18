# T3147.2.1 総合監査サマリーレポート

- 対象時点: 2026-12-17（`main` 累計 6,720 コミット / 完了アーカイブ済みタスク 3,116 件）
- 対象範囲: `T3135`〜`T3146` の全領域監査結果と実測品質の統合

## 1. 領域別完了サマリー（`T3135`〜`T3146`）

| タスク | 領域 | 主な達成内容 | 状態 |
|---|---|---|---|
| `T3135` | ランタイム・型契約 | `engine` レイアウト 75 アーキテクチャ / 498 プランと TS 型・契約テストの完全同期 | 完了 |
| `T3136` | GPU / WGSL 基盤 | 410 生成シェーダー + 29 `.wgsl` モジュールの構造検証と拡張シェーダー配置整理 | 完了 |
| `T3137` | 変換・量子化パイプライン | GGUF 委譲・Safetensors ヘッダ再利用・分割レジューム・bnb/AWQ/GPTQ/MLX 量子化統合 | 完了 |
| `T3138` | エンジン・推論拡張 | Encoder/Seq2Seq/Reranker/Lightning Attention/Mamba2/Classic Ops のモジュール統合と `SUBMODULES` 114 件登録 | 完了 |
| `T3139` | ベンチマーク・診断・UI 計画 | ベンチマーク表・OPFS 計画・`support_report` 全 145 ファミリー分類の完全カバレッジ | 完了 |
| `T3140` | カタログ・スキーマ | 全 2,121 モデル（145 ファミリー / 18 パッキング）の自動スキーマ生成・ドリフト 0 件化 | 完了 |
| `T3141` | ページ性能・起動最適化 | アイドルプリウォーム・SWR カタログキャッシュ・チャットウィンドウイング（`#chat` DOM 整合修正含む） | 完了 |
| `T3142` | テスト・CI 安定化 | Python/TS 契約テスト・アーカイブサイズ監査・互換マトリクス検証の安定通過 | 完了 |
| `T3143` | ドキュメント・ガイド整備 | 仕様・手順・孤立ページゼロ化（`docs/notes/README.md` 索引完全同期） | 完了 |
| `T3144` | 公開 API・MCP・配信準備 | MCP 6 ツール（`generate`/`translate`/`embed`/`decide`/`rerank`/`seq2seq`）統合完了。本番 GitHub Pages 実測（`T3144.2.3`）のみ外部実機待ち | 進行中（ソフトウェア完了） |
| `T3145` | モデルファミリー拡充 | 新規 34 ファミリー（VLM/Omni/Audio/TTS/Hybrid SSM/Encoder）の変換・分類・テスト網羅 | 完了 |
| `T3146` | 全履歴リグレッション監査 | `t3146-history-regression-audit.md` 作成および履歴整合・不変条件の再確認 | 完了 |

## 2. T3147 統合検証で検出・解消した実不具合

1. **NoPE アーキテクチャの RoPE テーブル生成不具合（`src/python/engine/layout_defs.py`）**: `d.layout.rope is None`（`mamba`/`mamba2`/`falcon_mamba`）で `rope_tables(d)` が空リストを返すよう修正（`94e25ae2`）。
2. **分割 Safetensors レジューム時のシャードスキップ不具合（`src/python/convert/conduct.py`）**: 先読み済み `shard_ahead` が残るシャードを `length == 0` 判定で誤スキップする不具合を修正しつつ `total_ahead` の進捗 `before` 集計を維持（`56d0d1e3`・`51c5fbdf`）。
3. **レジストリ・分類・DOM ID の同期漏れ**: `engine/__init__.py`（`SUBMODULES` 15 件追加）、`engine/support_report.py`（`_FAMILY_CATEGORY_MAP` 34 件追加）、`src/page/main.ts`（`#transcript` → `#chat` 修正）を解消（`56d0d1e3`）。

## 3. 未解決ブロッカーおよび外部依存の残存項目

- **ソフトウェア領域の未解決ブロッカー**: **0 件**
- **物理実機・外部本番環境に依存する残存項目（ソフトウェア検証対象外）**:
  - `T978.4.3` / `T979` / `T942` / `T2994`: 物理端末実測（iPhone 17 / Pixel 10 Pro / Chromebook / Windows + macOS ブラウザ実機）
  - `T3144.2.3`: GitHub Pages 本番環境での 3 OS × 5 ブラウザ COI・Lighthouse・Core Web Vitals 実測
  - `T104`: ブラウザ WASM FP16 拡張（保留）
