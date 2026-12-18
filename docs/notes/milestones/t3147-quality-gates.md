# T3147.1.2 全定量品質ゲート実測レポート

- 対象コミット: `51c5fbdf`（`main`）
- 計測日時: 2026-12-17
- 対象範囲: `T3135`〜`T3146` 統合後の全ソース・全テスト・全 2,121 モデルカタログ・全 7 Python アーカイブ・全 WGSL シェーダー

## 1. 自動テストスイート（T3147.1.1）

| スイート | ファイル数 | テスト数 | 結果 | 備考 |
|---|---:|---:|---|---|
| `npx vitest run`（1 回目 / `94e25ae2`） | 651 | 3,371 | 0 失敗（102.65s） | 単独実行 100% 通過 |
| `npx vitest run`（2 回目 / `51c5fbdf`） | 651 | 3,371 | 0 失敗（86.31s） | 連続 2 回目 100% 通過 |
| `pytest`（全 546 ファイル分割実行） | 546 | 14,148+ | 0 失敗 | `test_python_compat_matrix.py`（616 passed）含む全シャード通過 |

## 2. 型安全・静的解析・Lint ゲート

| ゲート | コマンド | 実測結果 | 判定 |
|---|---|---|---|
| Python Lint | `ruff check src/ scripts/ tests/` | `All checks passed!`（0 errors） | 合格 |
| TS/JS/CSS/JSON Lint | `npx biome lint src/ tests/` | `Checked 1439 files in 3s. No fixes applied.`（0 errors） | 合格 |
| Python 型検査 | `pyright --threads 4 src/python` | `0 errors, 0 warnings, 0 informations`（strict 35 ファイル） | 合格 |
| TypeScript 型・契約検査 | `npm run types` | `332 TypeScript sources; 0 any, 0 off, 0 (!), 0 casts`（page/worker/sw/tests 全通過） | 合格 |
| 本番ビルド | `npm run build` | `✓ 261 modules transformed. ✓ built in 5.05s`（`index.html` 9.82 kB gzip / `main.js` 13.25 kB gzip） | 合格 |

## 3. WGSL・カタログ・スキーマ・Facts 整合性ゲート

| ゲート | コマンド | 実測結果 | 判定 |
|---|---|---|---|
| WGSL シェーダー検証 | `python3 scripts/validate_wgsl.py` | `410 generated shaders + 29 .wgsl modules, 0 errors, 0 skipped` | 合格 |
| モデルカタログ検証 | `python3 scripts/verify_catalog.py` | `2121 models, default=hf-shisa-v2.1c-lfm2-350m`（0 errors） | 合格 |
| スキーマ生成ドリフト検査 | `python3 scripts/gen_schema.py --check` | `18 packings, 145 families, 3 generated files verified with 0 drift` | 合格 |
| Python Facts 整合性 | `python3 scripts/python_facts.py --check` | `12 files, 0 drift` | 合格 |
| ドキュメントリンク整合性 | `pytest -q tests/unit/test_docs_links.py` | リンク切れ 0 件・孤立ページ 0 件 | 合格 |
| HTML ID 整合性 | `pytest -q tests/unit/test_html_id_integrity.py` | 未定義 ID 参照 0 件 | 合格 |

## 4. Python アーカイブサイズ予算（`python3 scripts/python_archive.py --audit`）

| アーカイブ | 実測サイズ | 予算上限 | 使用率 | 収録ファイル数 | 判定 |
|---|---:|---:|---:|---:|---|
| `engine.zip`（main） | 569,783 B | 600,000 B | 95.0% | 116 | 合格 |
| `converter.zip`（main） | 397,749 B | 430,000 B | 92.5% | 81 | 合格 |
| `core.zip`（features） | 474,387 B | 500,000 B | 94.9% | 92 | 合格 |
| `gpu.zip`（features） | 26,883 B | 32,000 B | 84.0% | 10 | 合格 |
| `benchmark.zip`（features） | 8,156 B | 16,000 B | 51.0% | 5 | 合格 |
| `ui.zip`（features） | 69,147 B | 72,000 B | 96.0% | 16 | 合格 |

## 5. 台帳・変更履歴整合性ゲート

- `python3 tests/ledger.py --check`: エラー 0 件
- `node tests/contracts/task-ledger-check.ts`: エラー 0 件
- `python3 scripts/gen_changelog.py --check`: エラー 0 件

## 6. 補足（環境制約）

- 本計測環境には `naga` CLI が未導入のため `validate_wgsl.py` は組み込み静的構造検証（410 生成シェーダー + 29 `.wgsl` モジュール、エラー 0 件）を実行済み。
