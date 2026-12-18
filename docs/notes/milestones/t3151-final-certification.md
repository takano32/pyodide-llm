# T3151 全資産・全環境・全モデル極限高密度マトリクス検証・最終認定レポート

作成日: 2026-12-18

## 1. 概要

`T3151`（親 1 件・子 60 件 `T3151.1`〜`T3151.60`・孫 157,963 件・38.77 MB）を 5 ドメイン並列で検証・消化し、フル Vitest スイート実行で検出した回帰 4 件を修正して全 655 テストファイル / 3,400 テストおよび Python ユニットテスト・型・静的解析・WGSL・コード生成・スキーマ・ビルドの全通過を確認した。

## 2. 検出・修正した回帰（4 件）

1. `tests/contracts/contracts.test.ts`: `contract-runner.ts` の契約スクリプト数に合わせ期待値を `74` から `75` へ同期。
2. `docs/notes/python-ts-boundary.md`: `src/runtime/worker/convert.ts` の実測行数を `638` から `639` へ更新（`boundary-audit-t2940.test.ts` 通過）。
3. `tests/unit/page-decide-audit.test.ts`: `src/page/decide.tsx` の `./i18n.ts` インポート拡張に合わせ `mountLocaleToggle` と `t` を含む正規表現アサーションへ更新。
4. `src/runtime/worker/pyodide.ts`: `prefetchRuntime`（`:168`）と `prefetchNumpy`（`:183`）の `catch` コメントを `// no head start (including abort on cancel)` へ更新（367 行を維持しつつ `silent-check.ts` および `ts-symbols-t3143-2-audit.test.ts` の AbortError 規約を同時達成）。

## 3. 完了ドメインと検証実績

- **T3151.1〜T3151.15（全 15 ワークフロー・シェルスクリプト）**: `workflows-check.ts`（15 workflows ok）・全 `.sh` `bash -n` 構文チェック・全 15 `.github/workflows/*.yml` YAML/タイムアウト監査通過。
- **T3151.16〜T3151.31（型・静的解析・WGSL・コード生成・スキーマ・フル Vitest）**:
  - `npx vitest run`: **655 passed / 3,400 tests / 0 failed**（75 契約スクリプト・全 2,121 モデル×6 メモリ帯×14 環境プランナ・OPFS/PWA・WebKit/Wasm64 パリティ含む）。
  - `npm run types`: `types: ok`（332 TS ソース、`any` 0 / `@ts-*` 0 / `!` 0 / キャスト 0）。
  - `npm run lint`: `biome`（1,449 ファイル 0 指摘）・`ruff`・`pyright`（0 errors / 0 warnings）。
  - `scripts/validate_wgsl.py`: 410 生成シェーダ + 29 `.wgsl` モジュール 0 エラー。
  - `npm run codegen:check`: `build_catalog_split`（2,121 モデル 0 drift）+ `build_wgsl`（29 モジュール 0 drift）。
  - `scripts/gen_schema.py --check`: 18 パッキング / 145 ファミリー / 3 生成ファイル 0 drift。
  - `silent-check.ts`（ok）・`bundle-budget-check.ts`（`app_slow4g_tti=851ms < 2000ms` / `total_slow4g_tti=3430ms < 4000ms`）・`ci-check.ts`（15 passed）・`ci-wait-check.ts`（ok）。
- **T3151.32〜T3151.59（14 環境・カタログ 2,121 モデル・量子化・Python ユニットテスト）**:
  - `scripts/verify_catalog.py`: 2,121 モデル ok（default=`hf-shisa-v2.1c-lfm2-350m`）。
  - `pytest`（`test_docs_links`, `test_t3149_test_hygiene`, `test_t3149_catalog_deep_invariants`, `test_t3149_quant_zero_warnings`, `test_t3149_long_context_and_ops_parity`, `test_t3148_contract_sync`, `test_format_check`, `test_python_ts_boundary`）: **158 passed / 0 failed**。
- **T3151.60（全文書・台帳・ビルド）**: `docs-check.ts`（145 ファミリー / 2,108 HF / 2,084 GGUF / 308 Q8_0）・`gen_changelog.py --check`・`tests/ledger.py --check`・`npm run build`（2.59s）・`npm run build:embed`（18.60 kB / gzip 5.26 kB）全通過。
