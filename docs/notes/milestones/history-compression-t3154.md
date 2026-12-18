# 過去履歴の圧縮分析レポート（T1〜T3153・累計 6,518 コミット）

作成日: 2026-12-18

## 1. 履歴の 3 フェーズ圧縮サマリ

| フェーズ | タスク帯 | 主な到達点 | 固定化された不変条件・教訓 |
|---|---|---|---|
| **基盤構築期** | `T1`〜`T899` | Pyodide 推論エンジン・WASM SIMD / Memory64 カーネル・WebGPU パイプライン・COI Service Worker・台帳システム確立 | 依存バージョン非固定・Python 優先方針・`any`/`@ts-*` 0 件・実機 Jetsam/COI 制約の契約テスト化 |
| **機能拡張・境界整備期** | `T900`〜`T2821` | 3 層境界（Python / Worker Pyodide / TS・AS・WGSL）明文化・RAG/MCP/音声/ViT/LoRA/Prefix KV/SDK/15 CI 整備 | 実測で費用対効果の低い最適化（`T551`/`T566`/`T578`/`T579.2`/`T880`/`T881`）を `wont-do.md` へ明示隔離 |
| **大規模モデル・飽和検証期** | `T2822`〜`T3153` | 152 ファミリー・2,121 カタログモデル・410+29 WGSL・Vitest 655/3,400・pytest 13,885 全通過・Vite 動的 import 警告 0 件 | `TASKS.md` / `docs/tasks/README.md` / `CHANGELOG.md` が直近 300 コミットの約 67% を占め、台帳・境界・規約ズレが CI 失敗の主因 |

## 2. 定量分析で抽出した 6 つの構造的ボトルネック

1. **事前ゲート漏れによる CI 再発**: 直近の `Deploy to GitHub Pages` 失敗は `silent-check`・`python-ts-boundary.md` 未登録・`task-ledger-check.ts` の `T<num>` プレフィックス欠落に集中（→ `T3154`）。
2. **Python アーカイブ予算の逼迫**: `ui.zip`（69.1 / 72.0 KB・占有率 96.0%）・`engine.zip`（570.5 / 600.0 KB・95.1%）・`core.zip`（475.1 / 500.0 KB・95.0%）・`converter.zip`（399.1 / 430.0 KB・92.8%）が上限直前で、docstring 比率 7〜11% の圧縮なしでは次段の Python 移行が詰まる（→ `T3155`）。
3. **Layer 2 大型 TS UI パネルの残留**: `docs/notes/python-ts-boundary.md` 上に Layer 2 Worker Pyodide が 109 ファイル / 34,092 行残存し、上位を `src/page/json-schema-ui.ts`（1,332 行）・`rag-panel.ts`（983 行）・`history.ts`（869 行）・`support-report.ts`（769 行）が占める（→ `T3156`）。
4. **ベンチマーク表 TS 残留と唯一の整理対象**: `src/benchmark/tables/*`（Layer 1+2・22 ファイル / 2,207 行）と唯一の `整理対象 (T977.2)` である `vitest.config.ts`（56 行）が未完了（→ `T3157`）。
5. **次世代 WebGPU 拡張の未着手領域**: `T2999` ロードマップのうち Q4 KV キャッシュ・Dynamic Buffer Offsets / Indirect Dispatch・`timestamp-query` 計測統合が残存（→ `T3158`）。
6. **大型疎 MoE / ハイブリッド SSM / 自己投機の次段基盤**: `memory.ts`（942 行）・`opfs.ts`（906 行）の計画ロジック Python 化と MoE 先読み・SSM 共通抽象化・マルチトークン自己投機評価が残存（→ `T3159`）。
