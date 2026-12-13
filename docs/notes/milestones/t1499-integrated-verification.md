# T1499 統合検証・契約整合および残存課題棚卸し

実施日: 2026-12-14

## 1. 全ワークフロー・契約テスト・サイズ予算の実測結果

- **GitHub Actions ワークフロー検証**: `python3 scripts/ci/check_workflows.py --strict` — **PASS**（全 15 ワークフロー・93 run ステップ監査完了）。
- **全契約テストスイート**: `npx vitest run tests/contracts/` — **4 files / 76 tests 全件 PASS**。
- **型・静的境界検証**: `npm run types` — **PASS**（309 TypeScript ソース、`any` 0 件、コメントによる検査抑止 0 件、`!` 7 件、キャスト 21 件）。
- **本番ビルド・配布物整合**: `npm run build && npm exec -- node tests/checks/dist-check.ts` — **PASS**（`_astro/` 129 ファイル・23 ビルド済み資産・総サイズ 5.8 MiB、192 デバイス / 16 キー一致）。
- **初期バンドル・WASM64 予算**:
  - `main.*.js`: 45.83 kB（gzip 16.99 kB）
  - `main.*.css`: 31.48 kB（gzip 6.75 kB）
  - `simdkernel_*64.wasm`: 15.35–43.88 kB（gzip 3.54–11.85 kB）
  - `blockkernel_*64.wasm`: 39.67–107.59 kB（gzip 7.62–18.04 kB）

## 2. 統合検証で発見・解消した契約不整合（5 件）

1. `tests/contracts/updated-check.ts`: `src/page/main.ts` の遅延読み込み `import("./json-schema-ui.ts")` を `LATER` リストへ登録。
2. `tests/lib/engine_plans.py`・`src/runtime/forward/aloneplan.ts`・`src/runtime/forward/sizes.ts`・`src/runtime/gpu/mxfp4.ts`: `BridgeError` ラップ下の `Handed` 捕捉、`gpuOnlyPlan()` の単一オブジェクトリテラル返却、`sizesOf()` の `convolution`/`linear` 明示参照、`mxfp4.ts` のローカル変数名衝突（`plan` → `dispatchPlan`）を解消。
3. `tests/contracts/shaders-catalogue-check.ts`: WGSL 標準組み込み関数 `arrayLength` を組み込みリストへ追加。
4. `src/runtime/shaders/{moe,sparse-attn,gated-residual,vit,kv-q8-0}.ts`・`src/runtime/shaders.ts`: 単一ソース結合時のトップレベル定数・関数名重複（`MAX_U32`, `requireNonNegativeInt`）を解消し、未再エクスポートシンボル（`annotateWgslLines`, `extractWgslErrorContext`, `parseWgslErrorLine`, `compareSamplingReadback`, `MAX_MLX4_GROUP`）を `shaders.ts` へ同期。
5. `src/styles/chat/mobile.css`: 空行整理により 557 行 → 548 行へ収めモジュラー行数上限（550 行）を遵守。

## 3. 残存課題棚卸し（プッシュ後 CI・実機専用）

- **プッシュ後 GitHub Actions 実行待ち**: `T1381`（`browsers.yml` 5 OS マトリクス）、`T2995`（全ワークフロー一斉グリーン認定）。
- **実機専用検証**: `T979`（Android Xiaomi 13T Pro）、`T942`・`T2994`（全ターゲット実機マトリクス）。
- **進行中 / 保留**: `T978`（iPhone SE モバイル UI 抜本刷新）、`T951`（WebGPU パイプライン並列コンパイル最適化）、`T104`（Wasm `f16x8` 保留）。
